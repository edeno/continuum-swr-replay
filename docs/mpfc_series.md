# The mPFC series

> This doc describes the model of the rebuild's mPFC run, `rebuild-20261213`: five content weights per
> non-local event by the content series' places (`current`, `near_well`, `near_trunk`, `far_trunk`,
> `rec`; the lead, 2026-12-12), no event length, no "joint without one term" models, the matched-count
> control, the two place models (Q-place and Q-place-content, the lead's decisions of 2026-12-11), cohort
> format `mpfc_cohort_9` (plan rows M36, M39, M40, M44). The run is pinned, and Figure 7 and the mPFC
> reported values are made from it. The earlier draft runs were made with the earlier model (`cur`,
> `len`, `rew`; cohort format `mpfc_cohort_2`), whose cohort files this code refuses.

The models of what a medial-prefrontal cell does around the hippocampal events: one Poisson model per cell
and recording day of the cell's spikes in each 2 ms row of the day's well visits. They are built in the rate
series' form ([rate_series.md](rate_series.md)): a base built in steps, one model for each question, and one
model with every term. The lead's decisions, the notation and the comparisons are in the plan,
`.claude/docs/plans/regression-convention/phase-8c-mpfc-series.md`, in the git history before `cd4095d45` (its decisions table is in [history/2026-12-06-series-decision-records.md](history/2026-12-06-series-decision-records.md)); `models.MODELS` is the table the
code runs. The series has been fitted to the real spikes in the rebuild (run `rebuild-20261213`): Figure 7 is
drawn from that pinned run, and the mPFC reported values are read from it ("The run the figures read",
below). It is no longer a draft (the lead, 2026-12-14).

## The form

```r
gam(n_spikes ~ <terms> + offset(log(row length)), family = poisson)   # per cell and day
```

- The rows: the rate series' in-visit stop time of each epoch of the day at the decode's 2 ms bins, outside
  the reach of excluded time (`rows.day_rows`). A visit ends at the one setting `session_cache.VISIT_END`
  (by default the last bout of beam breaks that the turned-around rule keeps): the cohort stage reads each epoch's visits with
  `visit_intervals.prepared_port_experiences(..., visit_end=session_cache.VISIT_END)`, as the rate and
  content series do. The outcome is a cell's spikes in a row; the offset is
  the log of the row's length, so a baseline is a log rate per second. Rows come in pieces (runs of rows of
  consecutive bins); before each piece the day also stores each cell's spikes on the up to 75 bins of the
  epoch's time axis that are not rows (the lead-in, `rows.lead_in_bins`: the animal moving between two
  stops, the time before a visit; about 10 % more bins on a real day), counted by the same function as a
  row's (`rows.spike_counts`), for the own history only (`DayRows.lead_in`, `lead_in_counts`). No
  lead-in bin is in excluded time, and no rule is added for it: a row's left edge is more than 250 ms from
  excluded time, so the 150 ms before it are outside it (`rows.day_rows` refuses a day where a lead-in
  bin comes within one bin of excluded time).
- The cap on the time since arrival (rule 5 of the rebuild, the lead's decision of 2026-12-06; the run's
  `VisitRateSettings.visit_time_cap_s`, 60 s by default, `--visit-time-cap-s` on the plan's command line):
  a row whose time since its visit's first poke-in (at the row's center, the clock it carries) is later
  than the cap is not a row, by the one rule `well_visits.within_visit_time_cap`, and is counted
  (`after_visit_time_cap`, the rate series' reason). The stops' bins the rows are read from are the rate
  design's with no cap (`visit_cohort.cohort_rows(..., visit_time_cap_s=None)`), so the visit table is the
  one the rate and content series make before their cap; a 2 ms row is capped by its own clock, so the last
  row may end up to 1 ms past the cap, where the rate design cuts its bins at it. The non-local event sets
  leave out the events after the cap (`visit_cohort.not_at_risk_starts` with the run's cap, the content
  series' selection), and `E_lfp` the SWRs whose first sample is after it
  (`well_visits.window_in_analyzed_visit_time`; counted as `n_swr_start_after_visit_time_cap`). The arrival curve's
  basis is the run's (`series_form.clock_basis`: 0 to `arrival_range_s`, 60 s and 51 functions by default,
  `--arrival-range-s`).
- The analysis exclusions (rule 4, the lead's decision of 2026-12-07) are labels with one setting
  (`VisitRateSettings.analysis_exclusions`, `--analysis-exclusions` on the plan's command line; none applies
  while `pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN` is None, as now): the stops' bins are cut at the active
  intervals as at excluded time (`visit_cohort.cohort_rows(..., active_exclusions=)`), the non-local sets
  leave out the labeled events (`not_at_risk_starts(..., active_exclusions=)`), and `E_lfp` the SWRs whose
  window, from the start to the last sample, overlaps an active interval at all, as a non-local event is
  labeled (the lead's decision of 2026-12-08; `well_visits.window_in_analyzed_visit_time(...,
  exclusions=)`, counted as `n_swr_overlaps_analysis_exclusion`); the visit and the cap stay by the SWR's
  first sample. The artifact mask stays the only hard drop; the kernel's reach is
  kept clear of excluded time only.
- The events left out for the cap or an active analysis exclusion (the lead's decision of 2026-12-08) are
  treated as the events the analyzed-time rule dropped are: a non-local event the rate design lists for
  `after_visit_time_cap`, `in_analysis_exclusion` or `away_from_well` (`visit_cohort.not_at_risk_starts`; the
  reasons of `rows.LEFT_OUT_AS_DROPPED`, by the rate and content series' names; `family.epoch_nonlocal_rows`; the
  rate and content series keep the events of the first and the last in their event history, this series has
  none) and an
  SWR `E_lfp` leaves out for one of them, by the same rule (`rows.lfp_event_sets`: `away_from_well` when its
  window overlaps no other active reason's interval), enter the day's `dropped_windows` with that reason,
  beside the analyzed-time rule's (their `reason` its drop reason: `artifact`, `near_artifact`,
  `overlaps_dropped_event`). So the rows in their kernel's reach are counted by reason
  (`rows.dropped_reach`, `by_reason`), and no matched control window overlaps them. Those rows stay in
  the fit, as the rows near an event the analyzed-time rule dropped do (they are counted, not removed). An
  event left out only for starting with no at-risk time before it (on a stop's first sample, at a poke)
  is not a dropped window.
- One fit per cell and recording day, each epoch with its own baseline (`session`). The cells of a day
  share one design; each cell chooses the smoothness of every curve of its model (the clocks, each kernel,
  the own history) by its own REML, and keeps its own coefficients (`fit_day(choice="per_response")`, the
  default; `regression.response_search.select_response_penalties(choice="per_response")`): `DayFit.rho` has one
  row of log penalties per cell. The project lead's decision (2026-12-02, replacing the choice pooled over
  the day's cells): a kernel is held at zero at both ends, so its penalty pulls the whole kernel to zero,
  and under the pooled choice the cells with no response set the day's value; on a simulated day of 10
  cells with 3 weak responders the responders' kernels then read 4 to 21 % of their planted peaks. The
  pooled choice stays one setting away (`choice="pooled"`: one log penalty per curve per day, repeated on
  every cell's row of `rho`). Held penalties (a fold, a rerun) are one value per block for every cell
  (`responses.fit_responses`) or one per cell (`per_response.fit_each_response`).
- The search (`fit_day(search=..., finish=...)`, recorded in `DayFit.search`): the interleaved iteration of
  mgcv's `bam` alone is the default (`finish=False`; the project lead's decision M18); the exact Laplace
  REML search from its answer (`finish=True`) and the nested search of mgcv's `gam` (`search="nested"`)
  are one setting away, each with its tests. `DayFit.search` records the choice, the
  search, where it started and, per cell, whether its search converged and why not, its steps and
  evaluations and its interleaved iteration's stop. A cell whose own search did not converge (each cell's
  own choice) is not kept, whatever its Newton fit at the log penalties where the search stopped: its status
  is `fit.SEARCH_NOT_CONVERGED`, its coefficients, covariance and edf are NaN (its log penalties stay
  as the record of where the search stopped), every reading has `fit not kept` with the search's reason,
  the summaries count it among the cells without a value, and the fit stage's provenance counts such cells
  (`n_cells_search_not_converged`); a Newton failure keeps the Newton status.
- The visit terms (`s(t_arr)`, `rew`, `s(t_arr, by = rew)`, `s(t_leave)`, `well`) are the rate series'
  terms on the shared definitions (`series_form`): the clocks on `log(t + 0.1 s)` over their bases, the
  weak prior (below) on `rew` and on each well's level, one 0/1 column per well and no reference well. Each
  curve sums to zero over the day's rows.
- The weak prior (plan row M27; the project lead's option 1 of 2026-12-03 03:41: "a weak prior on every
  direction that no smoothness penalty touches, plus reward and wells, with one SD"): a Normal prior of mean
  0 and one SD `sigma` (`settings.weak_prior_sd`; the series' default `models.MPFC_WEAK_PRIOR_SD` = 3,
  kept by the lead on 2026-12-11; the comparison of SD 2, 3 and 4 was not run) on each coefficient below, held at `log(1 / sigma^2)` (`settings.weak_log_penalty`), not
  chosen by REML. The rate and content series keep SD 2 (`series_form.WEAK_PRIOR_SD`) on their simple
  coefficients and have no prior on their curves. Why: a cell that never fires within 150 ms of its own spike
  had no finite maximum in a model with the own history (the likelihood rises without bound along the own
  history's straight line, which its penalty does not touch; the 7 sparsest of 166 cells of the simulated day
  with the real cells' rates). A curve whose penalty has a null space has its coefficients in the
  eigenbasis of its penalty (`models.penalty_eigenbasis`; orthonormal, so the curve and its bands do not
  change): its null-space coordinate has the weak prior (a held block of its own, named
  `<curve> null space`), its penalized directions keep the smoothness penalty chosen by REML (a block of
  their own, full rank). The two blocks share no column, and the term's edf is the sum of both.

  | Term | What has the prior | One SD on the curve's scale |
  | --- | --- | --- |
  | `rew` | its coefficient, the log rate ratio of a row after the pump onset | a rate ratio of `exp(sigma)` |
  | `well` | each well's level, the log rate ratio of a row at that well (a 0/1 column; no reference well) | as `rew` |
  | `s(t_arr)`, `s(t_leave)` | the coordinate of the curve's straight line on `log(t + 0.1 s)` that sums to zero over the day's rows, as a unit vector of B-spline coefficients (a cubic B-spline's coefficients of a line are its values at the Greville abscissae, so the line's values there have root sum of squares 1 per unit of the coordinate) | a slope of at most `sigma / 11.17` per unit of `log(t + 0.1 s)` for the arrival curve (computed on the earlier basis of 43 functions over 0 to 20 s: at most a change of `0.47 sigma` in the log rate over the axis; the basis is now the run's, `series_form.clock_basis`, 51 functions over 0 to 60 s by default, for which these two numbers have not been computed again) and `sigma / 6.55` for the leaving curve (33 over 0 to 3 s: at most `0.52 sigma`); at most, because the line is centered where the day's rows sum it to zero, not at the middle of the Greville points |
  | `s(t_arr, by = rew)` | as `s(t_arr)`, the line summing to zero over the rows with `rew` 1 | as `s(t_arr)` |
  | `s(lag, by = own_spikes)` | the coordinate of the straight line on `log(lag + 2 ms)` through zero at 150 ms, as a unit vector of B-spline coefficients (proportional to the Greville abscissae less `log(152 ms)`) | the line's value at 2 ms is `-0.489 sigma` (at 4 ms `-0.434 sigma`, at 100 ms `-0.054 sigma`): with `sigma` 3, a log rate ratio of `-1.47` at 2 ms, a rate ratio of 0.23 |
  | the kernels, weighted or not | nothing: held at zero at both ends, their penalty has no null space (full rank), so the penalty, at least `exp(-10)` times the matrix, bounds every direction and the fit is finite | |
  | `session` | nothing: each epoch's baseline stays free; a cell silent in an epoch has that epoch's rows and baseline left out of its fit (`responses.Inactive`, as before) | |

  The prior is a guard, not a model of the cells: on a day of well-sampled cells whose visits reach the cap
  (8,400 to 20,600 spikes, 60 s visits, the default 60 s arrival basis;
  `tests/analysis/replay_models/mpfc/test_mpfc_weak_prior.py`) the readings moved by at most 0.0020
  (kernels), 0.0028 (own history), 0.0082 (simple values) and 0.093 (clock curves) of their standard errors
  at SD 3 against the same fit with the null-space blocks at log penalty -10 (SD 148, the bound of a held
  log penalty). On shorter visits, where the rows cover a smaller part of the clocks' axes, the prior moves
  the readings more: on 5 s visits 0.017, 0.053, 0.024 and 0.27 under the earlier 20 s basis, and on 1 s
  visits the clock curves by up to 8 standard errors: the prior binds where the rows do not identify a
  curve's line (simulation numbers, one seed each).
- A kernel `s(lag, by = E_x)`: a row's term is the sum of a curve over the events of the set whose start is
  within 250 ms of the row's center, at the lag from the event's start. The curve is a cubic P-spline with
  knots every 25 ms over -250 to 250 ms, held at zero at both ends, with a second-difference penalty, one
  penalty block per kernel; with both ends held, every shape of a kernel is penalized. The knots are 25 ms
  apart because with the 50 ms spacing of the earlier peri-event design a simulated response 15 to 40 ms wide
  was read about 40 % too small at its peak; the penalty, chosen by REML, does the smoothing. The curve at a lag
  is the log rate ratio of a row with one event of the set at that lag against a row with none within
  250 ms; two events add. `E_swr@lfp` places each `E_swr` event at its matched ripple's start. Which rows
  an event reaches is one function, `design.kernel_pairs`: the design, the simulation's planted truth,
  the observed rates around events and the folds' boundary counts all read it.
- The LFP's sets (`rows.lfp_event_sets`): `E_lfp` is every SWR of the detector whose first sample is in
  a well visit and no later than the cap, and whose whole window overlaps no active analysis exclusion
  (`well_visits.window_in_analyzed_visit_time`), at its own start; `E_lfp_only` is the SWRs of `E_lfp` that overlap no non-local event of the
  epoch (of the cohort or not) and no window the analyzed-time rule dropped. `E_lfp_only` is not the
  complement of the SWR events' ripples in `E_lfp`: two kinds of ripple of `E_lfp` are in no kernel of
  Q-lfp-only and the joint model, those whose only overlapping non-local events are outside the cohort (one
  that starts before the first poke-in, for example) and those that overlap a dropped window and no
  non-local event (unknown). `DayRows.event_counts` counts them per epoch: `n_swr_with_non_local` (the
  ripples that overlap a non-local event, of the cohort or not) and `n_swr_no_non_local_unknown`, beside
  `n_E_lfp_only`. An `E_lfp` event's `event_id` is the epoch's SWR label, unique within an epoch only.
- A weighted kernel `s(lag, by = E_x:m)`: the same with each event weighted by its `m` (`current`,
  `near_well`, `near_trunk`, `far_trunk`, `rec`, `rew`) less the mean of `m` over the events the kernel is built from: the day's events of the set with a
  start and a value of `m` that reach at least one kept row (in a fold, at least one kept training row).
  So the unweighted kernel is the response at the mean `m` of those events and the weighted one the change
  per unit of `m`; an event that reaches no kept row (in an epoch the support rule drops, or far from every
  row) is not in the mean. An event without a value
  of `m` leaves that weighted kernel only, and is counted. The weights are one function too,
  `design.centered_weights`, read by the design, the simulation and the folds' training constants.
- The arm weights (`rows.ARM_WEIGHTS`): a non-local event's shares on four of the content series' places
  (`content_cohort.PLACES`, each content row's `place`: the arm's place relative to the animal; the
  project lead, 2026-12-12: "Follow content fully"), each named as in the content series. `current`, the
  arm of the current well; `near_well`, the arm of the other well of the current patch; `near_trunk`, the
  current patch's trunk arm; `far_trunk`, the summed share on the trunk arms of the two other patches.
  Plain labels: "the current arm", "the other well of the patch", "the patch's trunk", "the other
  patches' trunks". The reference place, which has no term, is `far_well`: the arms of the four wells of
  the other patches. The previous well is no longer a weight of its own: it is the near well after a stay
  and a far well after a patch switch. Every event has every place, so no weight is missing. The four
  shares and the far wells' share sum to 1 for every event, so each share's weighted kernel is the change
  in the response per unit of content moved from the far wells to its place: "how the response changes
  when content is on this place instead of on the other patches' wells". History: plan row M36 (the
  project lead, 2026-12-03: "I want previous arm and the other arms in the next run of the model") gave
  `cur`, `prev` and `oth` (the other patches' leaf arms); plan row M44 (2026-12-04 12:43 PST, "add them
  all") added one `trunk` share and `rec`; measured on three real days, `trunk` beside the other three
  was nearly linearly dependent on them (condition number 6 to 11, a diagnostic, the class left out
  nearly empty), and the lead agreed at 13:31 PST to the content figures' classes (`cur`, `prev`,
  `trunk_cur`, `trunk_oth`, against the other leaf arms; cohort format `mpfc_cohort_8`). When the content
  series moved from those roles to the places (2026-12-11), the lead decided on 2026-12-12 that the mPFC
  series follows it fully: the four places replace the four classes, `far_well` replaces the other leaf
  arms as the reference, and `rec` acts on the visited far wells. `rows.nonlocal_event_sets` reads the
  shares from the content rows' `place` (`content_cohort.PLACE`), not by recomputing the places;
  `tests/analysis/replay_models/mpfc/test_mpfc_rows.py` checks each against the content rows' shares
  summed by place, that `current` is the share on the row whose role is `current` (the place and the role
  agree on the current arm), and that the four and the far wells sum to 1. An event with no current row,
  or more than one, is refused.
- `rec` (plan row M44), the content-weighted recency of what the event represents: over the event's rows
  where the content series' recency curve acts (`content_cohort.FAR_VISITED`, `far_well_visited` 1: the
  visited far wells, decision C11; not a far well never visited in the session), the sum of the share on
  the arm times `r - c`. It acts within the reference place (the visited far wells). `r` is the content
  model's own recency column, `log_trials_since_last_visit` (`content_cohort.SINCE_VISIT`: the log of the
  TRIALS since the arm's well was last visited, clipped to 1 to 200: the content series counts recency in
  trials, not in seconds). The content rows set `r` on the near well's row too, where the recency curve
  does not act; `rec` reads it only where `far_well_visited` is 1. `c` is the share-weighted mean of `r`
  over those rows of the day's non-local events of both
  kinds (`rows.recency_center`), computed once per day from the events (covariates only) and stored
  with the day (`DayRows.recency_center`, in the cohort file), so every fit, fold and simulation reads the
  same `rec`. An event with no such arm has `rec` 0 (no content on an arm with a recency), not NaN. Plain
  label: "arms not visited recently". This form is the author's proposal, which the lead agreed to (13:31
  PST): it is the linear form "response change = sum over arms of share times (place level + slope times
  recency)", so an event with little content on those arms weighs little, and no threshold is needed. A
  row the recency curve acts on with no finite recency is refused. `rec` is then centered again at the
  event level by `centered_weights`, as every weight. `test_mpfc_rows.py` checks `rec` against the content
  series' columns (`content_cohort.SINCE_VISIT`, `FAR_VISITED`) on the same rows.
- The share weights (`rows.ARM_SHARES`, `arm_0` to `arm_8`; the project lead, 2026-12-11): a non-local
  event's share on each of the nine arms, as the content series has them (the content rows' `candidate_arm`
  and `arm_fraction`): the summed `arm_fraction` of the event's rows on that arm, 0 (not NaN) when the event
  has no row on it. The nine sum to 1 for every event (`test_mpfc_rows.py` checks them against the content
  rows). Plain labels name the arm and its kind (`models.SHARE_LABELS`): "arm 3 (leaf arm, well 3)", "arm 6
  (trunk arm, patch 1)". They are read only by the place-difference terms of Q-place and Q-place-content
  (below), and **they are not centered**: each event is weighted by its raw share. Every other weighted
  kernel stays centered, and the columns of the models before the place models are unchanged (checked bit
  for bit against the merge base, 569ed6be7).
- The place-difference term `s(lag, arm, by = E_kind)` (`models.PlaceTerm`, built in
  `design.build_day_design`; the project lead, 2026-12-11, "try it"): beside the kind's plain kernel `g`,
  nine arm-difference curves `d_a(lag)`, each on the event's share on arm `a`, so the response to an event
  is `g + sum_a share_a d_a`, and to an event wholly on arm `a` it is `g + d_a`. The nine curves sum to
  zero at every lag, as mgcv's `"sz"` factor-smooth basis does: their coefficients are `(C kron I_K) gamma`,
  `C` the 9 x 8 orthonormal sum-to-zero contrast (`models.place_contrast`, the normalized Helmert contrast,
  a closed form) and `K` = 21 a kernel's coefficients, so the term's columns are `[X_1 ... X_9] (C kron
  I_K)` (`design.place_columns`, `X_a` arm `a`'s share columns, `design.share_columns`). Then `g` is the
  equal-weight mean of the nine arms' responses. The term has ONE smoothing parameter, shared by the nine
  curves: one penalty block `I_8 kron S` on `gamma`, `S` a kernel's second-difference penalty (the same
  basis, zero at both ends); because `C` is orthonormal this is the penalty `sum_a d_a' S d_a` on the nine
  curves. Why one term and one penalty: the first design (one kernel per arm in place of the plain kernel,
  each with its own penalty) failed in the limited simulated run (8 cells, seed 0, 2026-12-11). Each arm
  saw about a ninth of the events, REML flattened most arm kernels to zero (log penalty 10 to 14) and one
  arm took the whole response, often the wrong one (a cell planted at -1.95 on arms 0 and 7 and -0.65
  elsewhere read -1.6 on arm 5 and about 0 elsewhere), and Q-kinds beat Q-place held out for 7 of 8 cells.
  With `g` kept and one penalty on the differences, the shared response is estimated on every event and
  the differences are shrunk together toward no place effect. The support rule of an arm is the unweighted
  one (visits with a row its share reaches, a share above 0, and visits without), not the weighted rule of
  a centered kernel (a share is never negative). An arm that fails is left out of the term, the contrast is
  built over the arms that remain, and that arm takes `g` (no difference of its own); with fewer than two
  arms the term is left out (`DayDesign.left_out`, `terms_left_out`). Each arm's counts are in
  `kernel_counts` (`d(E_kind:arm_a)`, with `share_sum`, the summed share over the kind's events that reach
  a kept row, and `in_term`), and the content on the arms left out is recorded per day and kind
  (`design.place_shares_left_out`: the arms left out, their summed share, the kind's total, the fraction,
  and the term's reason when it is left out; stored in each fit's `design` reading table as
  `place_share_left_out`). The term is never in the joint model.
- The own history `s(lag, by = own_spikes)` (B6): a row's term is the sum of a curve over the cell's spikes
  in the 75 bins of the epoch's time axis before the row (bins `t - 75` to `t - 1`, 2 to 150 ms back),
  whatever those bins are (75 at a bin of exactly 2 ms; the count is the whole bins within 150 ms, and a
  real recording's bin is 2.00009 ms, so the real fits read 74 bins, 2 to 148 ms back): rows of the same piece, rows of another piece, or lead-in bins that are not rows.
  It never reaches before the epoch's first bin (the history is shorter there) and never reads another epoch
  (the project lead's decision M22, 2026-12-03; the convention of the nemos package: the history is made on
  the continuous counts, then the rows are selected). Until M22 it read only the earlier rows of the row's
  piece, so the 10 % of a real day's rows within 150 ms of a piece's start had a history cut short though
  the cell's spikes before the piece were recorded. The curve is on `log(lag + 2 ms)`, 10 basis functions,
  held at zero at 150 ms with a second-difference penalty (the rate series' event-history form). Its
  columns are each cell's own, made for a chunk of cells when the fitter asks for them, on the device
  (`design.OwnHistory`): the day's history support (its rows and lead-in bins) is laid out in time
  order, and a causal filter of the cell's counts there over lags of 1 to 75 bins adds a lag only when the
  bins between are all in the support (the support holds them for every row; `OwnHistory` refuses a day
  where it does not); the columns are gathered at the rows inside the device function. A row's columns do
  not depend on which rows a fit holds. Only the counts on the support are uploaded; the block, `(cells,
  rows, 9)` in float64, stays on the device for the fitter, and `OwnHistory.columns` brings one cell's
  columns at any rows back to the host for the other readers (the checks, the held-out score, the mgcv
  script).
- The support rule reads the design, with the visits as the units (`support.MIN_UNITS`): an epoch with too
  few visits loses its rows in every model of the day; a term or kernel that fails is left out of the day's
  design and recorded. No cell is left out for few spikes.
- A cell with no spike in one epoch of the day (the project lead's decision): that epoch's baseline would
  run to minus infinity, and in that limit the epoch's rows add nothing to the cell's other coefficients,
  so the cell is fitted without that epoch's rows and baseline, for that cell only
  (`regression.responses.Inactive`; the design stays shared). Its rate in that epoch is recorded as zero
  with the epoch's rows (`DayFit.silent_epochs`, and `silent_epochs` in the record's `model_settings`),
  and that baseline is NaN (`fit.SILENT_EPOCH`). A cell with no spike on any row is not fitted
  (status "no finite maximum", reason `fit.NO_SPIKE`); a cell whose own-history columns are zero
  on every row is not fitted in a model with the own history. Both stay in every table with the reason.
- A cell whose fit at its starting log penalties does not converge, after up to 5 more rounds of Newton
  steps from where a fit at the step limit stopped (`regression.response_start.SCREEN_CONTINUATION_ROUNDS`), is set
  aside for that model (in a fold, for that model and fold): it has no search, its status is its fit's
  ("no finite maximum", "step limit reached", ...), and its reason (`DayFit.set_aside`, the cells table's
  `why_no_value`, the held-out scores' `training fit failed: <status>; <why>`) names the status, the
  Newton steps and its starting log penalties. The rest of the fit goes on (since 2026-12-03; before, any
  status but "no finite maximum" stopped the whole fit, which stopped one fold piece of the cross-validation
  run `draft1cv`).
- A kernel is judged per cell too: a kernel of the day's design whose columns are zero on every row of a
  cell's fit (its events, or its events with a centered weight other than zero, reach only rows of epochs
  in which the cell is silent) is out of that cell's fit (`DayFit.cell_terms_left_out`, reason
  `fit.KERNEL_ZERO_ON_CELL_ROWS`). The fitter refuses an inactive penalized column, so the columns
  stay in its design; with no row of the cell to carry them, its penalty alone holds them at zero and the
  cell's other coefficients are those of the fit without them. Their coefficients, covariance, edf and log
  penalty are NaN for that cell; every reading of the kernel for that cell (its curve, a difference with
  it, its peak, its penalty row) is NaN with `term left out`, the summaries count the cell among the cells
  without a value, and the held-out comparison gives that cell no gain for the kernel (`term not fitted`).
  No threshold is put on the number of events that reach a cell's rows: a kernel with a few events there is
  fitted and read.
- Where each cell's search starts (`fit_day`): from that cell's log penalties in the parent model's fit of
  the same day (`parent`; the table's parent order is the order of a day's fits) for the curves the two
  share, and at the cell's own mgcv starting values for a new curve or without a parent. Every start ends
  at the cell's own optimum. A curve shrunk to its penalty's null space in a cell (the edf of its REML
  block, its penalized directions, within 0.01 of 0: a clock curve or the own history is left with its
  straight line under the weak prior, and a kernel, whose null space is empty, is flat at zero) has a flat
  score; the search moves it to the upper bound at once instead of walking there, and
  `DayFit.in_null_space` (cells by blocks, and `in_null_space` in the record's `log_penalty` entry) marks
  it. A flat kernel has a narrow band at zero; that is not evidence that the cell does not respond (the
  share of such cells is read, below). This holds for a kernel some row of the cell's fit carries: a kernel
  whose columns are zero on every row of the cell's fit has a score flat at every log penalty, and before it
  was taken out of the cell's fit (above) such a kernel ended at the lower bound, flat at zero with a
  standard error near 1,900 (the model review of 2026-12-02, its E3 day). Under the pooled choice the search starts from the parent's day
  value, else mgcv's starting values pooled over the cells or the grid on 16 cells
  ([regression_fitter.md](design/regression_fitter.md), "Many responses on one design").

The author's choices that change what a model is (each listed in the module docstrings of
`design` and `fit`): the lag is measured to the row's center; an event's kernel reaches every row of its epoch
within 250 ms, rows of another visit among them; the weighted kernels are centered over the day's events
that reach a kept row, not per epoch, and not divided by an SD; an `E_swr@lfp` event without a matched ripple start leaves that kernel.

## The table

Each model is its parent's terms and the terms in "Adds". Every question model and the joint model in this
table are on the full base B6.

| Model | Layer | Parent | Adds | Question |
| --- | --- | --- | --- | --- |
| B0 | base | - | `session` | How much does the cell fire in each epoch? |
| B1 | base | B0 | `s(t_arr)` | Does its firing change over a visit? |
| B2 | base | B1 | `rew` | Is it different after a reward? |
| B3 | base | B2 | `s(t_arr, by = rew)` | Does the reward effect change with time since arrival? |
| B4 | base | B3 | `s(t_leave)` | Does it change before leaving? |
| B5 | base | B4 | `well` | Does it differ between the wells? |
| B6 | base | B5 | `s(lag, by = own_spikes)` | Does it depend on the cell's own recent spikes? |
| Q-event | question | B6 | `s(lag, by = E_nonlocal)` | Does activity change around a non-local event? |
| Q-kinds | question | B6 | `s(lag, by = E_swr) + s(lag, by = E_noswr)` | Do the two kinds differ? |
| Q-lfp | question | B6 | `s(lag, by = E_lfp)` | The comparison: only the SWRs the LFP detects |
| Q-control | question | Q-lfp | `s(lag, by = E_noswr)` | The control: a No SWR event with every LFP SWR in the model |
| Q-lfp-only | question | Q-kinds | `s(lag, by = E_lfp_only)` | Does an SWR with no non-local event change activity? |
| Q-lfp-only matched | question | B6 | `s(lag, by = E_swr_matched) + s(lag, by = E_swr_rest) + s(lag, by = E_noswr_matched) + s(lag, by = E_noswr_rest) + s(lag, by = E_lfp_only)` | Does an SWR with no non-local event change activity as often as the same number of SWR and No SWR events? |
| Q-lfp-start | question | B6 | `s(lag, by = E_swr@lfp) + s(lag, by = E_noswr)` | Is the non-local event's start a better alignment than its ripple's start? |
| Q-content | question | Q-kinds | `s(lag, by = E_swr:current) + s(lag, by = E_noswr:current) + s(lag, by = E_swr:near_well) + s(lag, by = E_noswr:near_well) + s(lag, by = E_swr:near_trunk) + s(lag, by = E_noswr:near_trunk) + s(lag, by = E_swr:far_trunk) + s(lag, by = E_noswr:far_trunk) + s(lag, by = E_swr:rec) + s(lag, by = E_noswr:rec)` | Does the response depend on how much of the event represents the arm of the current well, the other well of its patch, its patch's trunk, the other patches' trunks (each instead of the other patches' wells) and arms not visited recently? |
| Q-reward | question | Q-kinds | `s(lag, by = E_swr:rew) + s(lag, by = E_noswr:rew)` | Does it depend on reward on this visit? |
| Q-place | question | Q-kinds | `s(lag, arm, by = E_swr) + s(lag, arm, by = E_noswr)` | Does a unit respond differently depending on which arm the event represents? |
| Q-place-content | question | Q-place | `s(lag, by = E_swr:current) + s(lag, by = E_noswr:current) + s(lag, by = E_swr:near_well) + s(lag, by = E_noswr:near_well) + s(lag, by = E_swr:near_trunk) + s(lag, by = E_noswr:near_trunk) + s(lag, by = E_swr:rec) + s(lag, by = E_noswr:rec)` | Does the response depend on the arm the event represents beyond the arm's relation to the animal? |
| joint | joint | Q-kinds | `s(lag, by = E_lfp_only) + s(lag, by = E_swr:current) + s(lag, by = E_noswr:current) + s(lag, by = E_swr:near_well) + s(lag, by = E_noswr:near_well) + s(lag, by = E_swr:near_trunk) + s(lag, by = E_noswr:near_trunk) + s(lag, by = E_swr:far_trunk) + s(lag, by = E_noswr:far_trunk) + s(lag, by = E_swr:rec) + s(lag, by = E_noswr:rec) + s(lag, by = E_swr:rew) + s(lag, by = E_noswr:rew)` | What is each with every other term in the model? |

**The place models** (the project lead, 2026-12-11). A place is one of the nine arms. Q-place is Q-kinds
with each kind's place-difference term (above): it keeps each kind's plain kernel `g`, and Q-kinds is
Q-place with the nine differences zero. Q-place-content adds the centered content weights `current`,
`near_well`, `near_trunk` and `rec` of each kind, but not `far_trunk` (`models.PLACE_CONTENT_OMITS`): an
event's `near_trunk + far_trunk` is its share on the three trunk arms, so a `far_trunk` kernel `h` is
represented by the arm differences `d_a = h (1[a trunk] - 1/3)` together with a shift of `g` by `h / 3` and
a `near_trunk` kernel of `-h`; beside the place-difference term it would be identified only through the
penalties, and it is left out (the same reason `trunk_oth` was left out when the weights were roles). The other content weights change with the animal's well from
visit to visit while the arm does not, so they are identified beside the term on a day whose visits are at
several wells (tested on a synthetic day: the fit converges with no NaN). Q-content is unchanged, and the
joint model has no place-difference term.

The event's length is in no model (the project lead, 2026-12-03 16:40 PST: "5. Take it out", and 16:53:
"Standalone length can go"): the series has no `len` weight, no Q-length and no length in the joint model.

**The matched-count control** (`Q-lfp-only matched`; the project lead, 2026-12-03 16:40 PST, "6. Yes"). The
share of cells whose band excludes zero depends on how many events a kernel rests on, and the SWRs with no
non-local event are few (33 to 341 a day on the draft run, against 327 to 1,105 SWR events). In this model the
response to each kind of non-local event is estimated on as many events as the ripple-only response: in each
epoch `m` events of `E_swr` (`E_swr_matched`) and `m` of `E_noswr` (`E_noswr_matched`) are drawn without
replacement, `m` the epoch's `E_lfp_only` events (every event of a kind that has fewer), and the events not
drawn keep kernels of their own (`E_swr_rest`, `E_noswr_rest`), so every event's response is still modeled and
none leaks into the baseline or a neighbor's window. Five kernels on the full base, parent B6 (it replaces the
two kinds' kernels, so it does not extend Q-kinds or Q-lfp-only); no session-base variant; in no held-out
comparison: it is read (curves, peaks, responding shares) to set the share of cells responding to ripple-only
events beside the share responding to the same number of SWR and No SWR events. The draw
(`rows.matched_event_sets`, added to a day by `with_matched_sets` in the cohort stage) is one stream per
epoch and set, keyed by the run's seed (the plan's `seed`), the day, the epoch and the set; it reads and
changes no other set (tested), so every other model's inputs are those without it.

The variants that are fitted beside the table (`models.VARIANTS`, made by `on_base`): every question
model but the matched-count control, and the joint model, on the session base, named `<model> on B0` (B0's terms and the terms the model adds
to B6; among them `Q-place on B0`, whose parent is `Q-kinds on B0`, and `Q-place-content on B0`, whose parent is `Q-place on B0`), and `Q-kinds on B5` (the visit terms without the own history). Every model that is fitted, the table's
and the variants, is in `models.ALL_MODELS`.

## The code

| Part | Where |
| --- | --- |
| The rows, the cells and the event sets of a day | `analysis/replay_models/mpfc/rows.py` |
| The axes and bases, the terms, the model table | `analysis/replay_models/mpfc/models.py` |
| A day made ready, the design of a day and model | `analysis/replay_models/mpfc/design.py` |
| The fit over the day's cells | `analysis/replay_models/mpfc/fit.py` |
| The readings of one fit | `analysis/replay_models/mpfc/readings.py` |
| The readings over cells, days and animals | `analysis/replay_models/mpfc/summaries.py` |
| The goodness of fit of a day fit | `analysis/replay_models/mpfc/checks.py` |
| The observed responses with nothing fitted, the theta-phase modulation | `analysis/replay_models/mpfc/plain_responses.py` |
| Synthetic days made by hand, for the tests and the check against mgcv (no real table read) | `analysis/replay_models/mpfc/validation/synthetic_days.py` |
| Our side of the check against mgcv: the synthetic day, the fits, the export for R and the agreement | `analysis/replay_models/mpfc/validation/mgcv_comparison.py` |
| The held-out comparison of the models, per cell | `analysis/replay_models/mpfc/comparison.py` |
| Many responses on one design, REML pooled over them | `analysis/regression/responses.py` |
| What the families share | `analysis/replay_models/series_form.py`, `series_readings.py` |
| The cells a run fits, the stored fits, the reading and summary tables of a run, the truth joins | `analysis/replay_models/mpfc/io.py` |
| The one reader of a run and its held-out stage, for Figure 7 and the mPFC summary: the pinned folders, the tables by name, the checks, the record of what was read | `analysis/replay_models/mpfc/run_reader.py` |
| The runner | `scripts/replay_models/mpfc/` ("How to run", below) |

The readings of one fit, per cell (`readings`): `kernel_curves` (each kernel on a 10 ms grid from -240 to
240 ms), `kernel_difference_curves` (SWR less No SWR, its band from the joint covariance),
`own_history_curves`, `clock_curves` (the arrival and leaving curves and the reward effect), each with the
estimate, its standard error, the pointwise band and the simultaneous band (`regression.bands`); and
`simple_values` (`rew`, each well's level less the mean of the day's wells with a level). A clock curve
is banded inside its clock's drawn range only, by the rule the rate and content series use
(`series_form.in_drawn_range`, `DRAWN_CLOCK_ENDS_S`: 0 to 8 s after arrival, 3 s to 0 before leaving): its
simultaneous band's critical value is taken over the drawn points, its table carries `drawn_end_s`, and the
curve over the animals takes its critical value over the same points (`series_readings.curve_over_animals`).
The read stage gives each point of a clock curve the day's rows in its cell by the visit's state
(`rows_<state>`, `readings.clock_row_counts`: the cells of `series_form.clock_cells`, the last also holding
the rows beyond the range), the same for every unit of the day; the day tables keep them, and the curve over
the animals sums them and counts the days and the animals with a row at or past each point
(`n_days_reaching`, `n_animals_reaching`), as the rate and content tables do. A value that
cannot exist has `why_no_value`, with a reason of `series_form.NO_VALUE_REASONS`. The terms left out are
named in one vocabulary, the term keys (`s(lag, by = E_swr)`, `well`) that `series_form.term_left_out` looks
up: `terms_left_out` of the records' `model_settings` (the day's design's and the cell's own), of the design
table and of the held-out scores. A term with a piece left out (one well's column without support) is left
out as a term, as in the rate and content series: the fit has only a part of it, so the comparison gives it
no gain; the design table's row still lists the columns of its other pieces (`in_design`) and its `left_out`
reason, and the pieces are listed by design name (`pieces_left_out` of the design table, `left_out` of the
records).

## The readings

Every population number is reduced cell -> day -> animal (`summaries`): a day's value is
computed from its cells, and from there on a day plays the part of a day fit of the rate and content
series, so the shared readings take it to the animals (`series_readings.curve_over_animals` and
`spread_over_days` for a curve, `regression.units.summarize_units` for a value). Each day weighs once in its
animal and each animal once; the interval is the project's over the animals (the t interval of
`regression.units`, [development.md](development.md), "Reported numbers"), and the spread over the days
inside an animal is read beside it. An animal with one recording day needs nothing more. A cell without
a value stays in every table with its `why_no_value`; each day row counts its cells with a value
(`n_cells`) and without one, in all and per reason (`n_cells_without_value`,
`n_cells_without_value_<reason>`), and each summary over the animals sums those counts beside its own
counts of days (`n_units`, `n_units_without_value`). No cell is left out for few spikes or a wide band. The
summaries take one setting that leaves units out, a firing rate over the day's rows below which a unit is
not summarized (the `summarize` stage's `--min-rate-hz`, default none); the units it leaves out are counted
per day (`units_below_rate`).

A kernel's rows carry its `event_set` and `weight` (`place` empty). A place-difference term gives two
curves per kind and arm, with `weight` the arm's share weight and `place` the arm named plainly
(`models.SHARE_LABELS`: "arm 3 (leaf arm, well 3)", "arm 7 (trunk arm, patch 2)"): the arm's difference
`d_a` (term `d(E_kind:arm_a)`) and the response to an event wholly on the arm, `g + d_a` (term
`k(E_kind:arm_a)`), whose band is from the fit's covariance of `g` and the term. Every reading reduces them
as any kernel. An arm left out of the term by the support rule has no difference that day (NaN, with the
reason in `why_no_value`) and its response is `g`; a term left out has NaN for both
(`readings.kernel_curves`; tested in `test_mpfc_place_models.py`).

| Reading | Per day | What it cannot say |
| --- | --- | --- |
| The mean curve (`cell_curves_by_day`) of each kernel, the kernel difference SWR less No SWR, the own history and the clock curves | the plain mean over the day's cells with a value at every grid point, each cell once (no weighting by rate or precision) | cells respond with either sign, so the mean cancels responses of opposite sign: a flat mean is not "no response". It is read with the two readings below. An absolute curve is not built: noise alone makes it positive |
| The share of responding cells (`responding_cells`, `responding_share_by_day`), per kernel and for the kernel difference | a cell responds when its simultaneous band excludes zero somewhere on the grid; its `call` is `above` (above zero somewhere, never below), `below`, `both` or `none` (the column is `call`, not `response`, which every stored table holds as the run's label); the shares of the cells with a value, with the band's nominal level (`band_level`) | the share of cells called with nothing planted is not the band's nominal 5 %: it is measured in the simulation, and the share is read against it |
| The SD over cells (`cell_sd_by_day`), per kernel | the sample SD (ddof 1) over the day's cells at each lag, with its noise floor `sqrt(mean(se^2))` beside it, not subtracted (the rate series' SD over the wells and its floor, [rate_series.md](rate_series.md), "The well") | the SD is biased upward by estimation noise: E[SD^2] is the true curves' variance plus the floor squared, so an SD near its floor says the cells' responses do not differ more than their noise; NaN with fewer than two cells |
| Peak time and sign (`peak_of_curve`, `peak_times`, `peak_times_by_day`), per kernel and per place curve (each arm's difference and response, as in `kernel_curves`) | each cell's lag of the largest absolute value of its curve on the grid, its sign and value, and an interval for the lag (2.5 and 97.5 % of the peak lag over 2,000 seeded draws of the curve from the fit's covariance); per day the median and quartiles of the peak lags and the share of positive peaks, over every cell and over the responding cells, both with counts | a cell with no response still has a peak (its interval is wide); on a 10 ms grid |
| The simple values (`cell_values_by_day`): `rew` and the well levels | the mean over the day's cells with a value | as the mean curve, the mean of signed values cancels |

| The cells' smoothness (`penalty_states_by_day`, from the penalty table, its REML blocks: a curve's null-space block is held and not read), per curve chosen by REML | the share and count (`n_cells_flat`) of the day's cells whose curve is at its flat state (`in_null_space`), and the 25, 50 and 75 % points of the cells' log penalties | a flat kernel's band is narrow at zero, which is not evidence of no response: the count says how many cells' kernels were read in that state; a cell's bands are conditional on its own log penalties |

A band is the posterior's: where the rows do not identify a direction of a curve (the own history's
straight line for a cell that never fires soon after its own spike, a clock curve's line beyond the rows'
clock values), the band of that direction is the weak prior's, about `sigma` wide on the scale of the
table above, not the data's.

A model fitted on two bases is read with `beside_variants`: each reading of a model beside the same reading
of its variants (`Q-kinds` beside `Q-kinds on B0` and `Q-kinds on B5`), with the difference of each
variant from the model; a reading only one of them has is kept, NaN for the other.

The choices that set what a number means are listed in the module docstring of `summaries`
(the plain mean over cells; a day with one cell enters its animal's mean; the reason of a day with no cell
with a value; the three disjoint response classes; the SD's ddof 1; the peak's rule on a tie and its
interval).

## The check against mgcv

The same models by mgcv, on one synthetic day (the day, our fits and the agreement are
`analysis/replay_models/mpfc/validation/mgcv_comparison.py`; `scripts/checks/compare_mpfc_series_to_mgcv.py` and `.R`
call R and print the tables; the fixture is compared by `tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py`): a kernel is
`s(L, by = W, bs = "ps", k = 23, m = c(2, 2), pc = list(L = c(-0.25, 0.25)))` (both ends held by the two point
constraints), the own history `s(Lo, by = Wo, bs = "ps", k = 10, m = c(2, 2), pc = log(0.150 + c))`, the
reward-effect curve `s(la, by = rew)` with `pc`'s general linear constraint (its mean over the rows with `rew`
1 is zero), `rew` and the wells by `paraPen`, and the weak prior on each curve's null space by
`select = TRUE`, the penalty `U U'` that mgcv adds on the null space of a smooth's penalty (`U` orthonormal in
its constrained coefficients, not rescaled: `S.scale` 1), with its `sp` fixed at `1 / sigma^2` (`gam`'s `sp`
argument; the kernels have no null space and get none). Both are the squared length of the B-spline
coefficients' projection on the null space, since both constraints are orthonormal and remove the same
direction; the script checks it on a random curve of each split term (ours and mgcv's quadratic forms
agree to rounding), and the fixture keeps the check. At the same penalties the curves, standard errors, linear
predictor, deviance, edf and REML score agree to rounding; `fit_day`'s per-cell choice on the whole day
agrees with mgcv's REML fit of each cell alone to the searches' tolerance; mgcv's fit of the cells stacked, each with its own copy of every term and the copies'
smoothing parameters tied by `id`, makes the same pooled choice with the same curves and bands; and mgcv's
REML scores summed over the cells are smallest at the pooled choice (`fit_day(choice="pooled")`).

## The validation

Simulated spikes on the real rows (`analysis/replay_models/mpfc/simulation.py`): the rows of a
day, its visits, its event sets and every covariate are the real ones; only each cell's count in each row is
drawn, from a planted truth, so the design, the fit and the readings are the series' own functions.

- **The planted rate** of a cell, on the log scale per row: a rate for each epoch (log-normal over cells);
  the base, an amplitude per cell times a fixed shape over each clock (flat beyond the clock's basis range,
  as the model's curves are), `rew` and its reward-effect shape, and a level per well; a response around
  the events of each planted set, a Gaussian bump over the lag defined as a function of the lag in seconds
  (not as basis coefficients, so it need not lie in the kernel's basis), with a share of cells responding,
  of either sign, with their own size, peak and width; a weighted response scaled by the event's weight less
  the mean over the set's events that reach a row the fit keeps (the model's centering); and the own history, a curve over the lag
  (a refractory dip, optionally a burst bump or a hard refractory period). The events reached and the lags
  are the model's kernel's; responses to overlapping events add on the log scale.
- **The draw**, forward in time: the own history reads the cell's drawn spikes in the 75 bins before a bin,
  at the lags of the model's own-history columns (`design.OwnHistory`), so each cell's bins of the
  history support, its rows and the lead-in bins, are drawn in order within each epoch
  (`simulation.history_support`; a JAX scan over them, the cells of a chunk at once; chunks of
  cells in threads), and the counts drawn on the lead-in bins feed the history of the bins after them as
  the model reads them and are stored with the day. On a lead-in bin the planted rate is the cell's rate of
  the epoch times its own-history effect: the visit terms and the kernels are defined on the rows only. A
  count is the Poisson quantile of a uniform at the bin's expected count, or, as an option, at most one
  spike per bin (`1 - exp(-rate dt)`, the same uniform). The random streams are keyed by the data set's
  seed, the day, the cell and a purpose, never by the scenario, so scenarios that plant the same term share
  its draw, and where two scenarios' rates agree on a row their counts agree. The rows' uniforms and the
  lead-in bins' are two streams (`spike_uniforms`, `lead_in_uniforms`): without an own history the rows'
  counts are those drawn before the lead-in was drawn. The planted truth of every reading is unchanged.
- **The scenarios** (`SCENARIOS`, each with what it tests and what would count as a failure): `nothing`;
  `every_effect`; each term alone (`swr_only`, `noswr_only`, `lfp_only_only`, `content_only`,
  `reward_only`); `equal_kinds` (the same response, cell by cell, to SWR events, No SWR events and the
  ripple-only SWRs: the matched-count control's three matched kernels must call about the same share of cells,
  the kernels on every event more for the non-local kinds); `lfp_truth` (one response on the LFP's SWRs at the ripple's start: Q-lfp
  must beat Q-event, and Q-lfp-start Q-kinds, on held-out data) and its mirror `nonlocal_truth` (paired: the
  same cells respond, with the same sign, size, peak and width, drawn from one stream, `PlantedResponse.stream`);
  `near_well_only` (the response changes with the share on the arm of the other well of the current patch
  alone: do the current-arm or trunk weights take it? It replaces `previous_arm_only` since the previous
  well is no longer a weight); `recency_only` (the response changes with `rec` alone, M44:
  do the four share weights take it?; `every_effect` plants the five content weights, `current`,
  `near_well`, `near_trunk`, `far_trunk` and `rec`; `content_only` plants `current`; each planted weight's
  median size is 0.8 per raw unit, `rew`'s 0.5); `place` (the place models, 2026-12-11: each kind's response the
  share-weighted mix of nine arm responses, `PlantedResponse` on the share weights, not centered, as the
  model reads them; a cell's nine arm responses of a kind are its one drawn response to the kind,
  `stream`, times the arm's `scale`, `PLACE_SCALES`: three times on arm 0, a leaf arm, and arm 7, a trunk
  arm, once on the others: Q-place's `g + d_a` must read larger on arms 0 and 7); `place_only` (named
  `role_only` before 2026-12-12; a plain response and a `current` response on each kind, with no other
  dependence on the arm: Q-place-content's arm differences must hold zero while its `current` kernel holds
  the change); `slow_visit_only` (a strong base, no event response: how much a kernel takes on the session base against
  the full base); `own_history_only` (the same for a strong own history); `outside_basis` (a response 3 to 8
  ms wide); `low_rate` (cells at 0.1 to 1 Hz).
- **The place models' limited run** (`scripts/replay_models/mpfc/run_place_simulation.py`; run on
  2026-12-11 with the first design, one kernel per arm, which failed, above; not yet run with the
  place-difference term): one synthetic day (`validation/synthetic_days.py`, 2 epochs of 80 visits of 2 s,
  six events a visit, 20 cells; no real table is read), the planted truths `nonlocal_truth` (no place
  effect), `place` and `place_only`, and Q-kinds, Q-content, Q-place and Q-place-content on B6 with their
  fits, readings, truth, the content left out by support, and the two place comparisons held out (`run`;
  `time` times one fit of one cell). Measured on 14 CPU cores (2026-12-11), with the first design: one
  Q-place-content fit of one cell took 57 s (696 columns, 160,000 rows, converged, the compilation
  included); a smoke run of one cell, Q-kinds and Q-place on `place`, took 15 s and 35 s to fit and 192 s
  for the held-out folds. With the place-difference term: one Q-place-content fit of one cell took 46 s (696 columns, converged).
- **The truth** (`truth_table`): for every model of the table and its variants, every cell and every
  reading (each kernel on its grid, the kernel difference, the own history, the clock curves, the reward
  effect, `rew`, the well levels), the planted value on the reading's scale and the model's centering: a
  kernel is the planted response on its set (per raw unit of the centered weight for a weighted kernel); a
  clock curve is the planted curve less its mean over the day's rows; the reward effect is `rew` plus its
  curve; `rew` is its amplitude plus the curve's mean over the rows with `rew` 1; a well's level is less the
  mean of the day's wells. A kernel on a set that shares events with a response planted on a set the model
  cannot represent (Q-lfp under `nonlocal_truth`) has no truth, with the reason. Each row says whether the
  model holds every planted term. Beside it, per cell, whether it truly responds, its peak time and sign; per
  day, the mean and SD over cells of each kernel's truth and the share of cells that respond.

Every planted size is the author's default (`Nuisance`, the scenarios' scales), to be replaced by values
measured on the real cells.

**Each cell's own smoothness against the pooled choice** (simulation numbers from a scratch script that
is not kept in the repository: measured once, not rebuilt by any command here; Q-event on B0,
`nonlocal_truth`, 2 epochs of 40 visits of 1.5 s, 4 events per visit, seeds 1 to 5). Per responder: the
estimate at the grid point nearest its planted peak over the truth there; whether its simultaneous band
excludes zero somewhere; whether the band holds the whole planted curve, and the share of grid points it
holds; per non-responder whether its band excludes zero (a false call).

| case | choice | responders | peak / truth, median (quartiles) | band excludes 0 | holds the whole curve | grid points held | false calls | flat kernels, non-responders |
|---|---|---|---|---|---|---|---|---|
| 10 cells, each responding with probability 0.5, median size 1 | per cell | 20 | 0.63 (0.45-0.77) | 18 | 6 | 0.94 | 0 / 30 | 16 / 30 |
| | pooled | 20 | 0.47 (0.34-0.73) | 16 | 4 | 0.85 | 0 / 30 | 0 / 30 |
| 20 cells, the nuisance's defaults (30 % responders of either sign, median size 0.5, about 5 Hz) | per cell | 26 | 0.51 (0.31-0.79) | 18 | 7 | 0.91 | 3 / 74 | 40 / 74 |
| | pooled | 26 | 0.33 (0.17-0.43) | 15 | 3 | 0.76 | 3 / 74 | 0 / 74 |

On the case of the pooled-penalty scan (seed 1, 3 weak responders) the responders' peaks read 0.21, 0.57 and
0.28 of the truth per cell (2 of 3 bands exclude zero) against 0.10, 0.21 and 0.04 pooled (none), the pooled
log penalty 10.0. Both choices shrink a narrow peak: the whole planted curve is inside the band for a
minority of responders either way. With each cell's own choice most non-responders' kernels are flat (their
log penalty at the upper bound), a narrow band at zero.

## Goodness of fit

`analysis/replay_models/mpfc/checks.py` (`day_checks(fit, prepared)`) checks a stored day fit
against the day it was fitted on. Each cell's expected count on each row is rebuilt from the fit: the shared
columns of the day's design, the cell's own-history columns from its observed spikes, the offset; the rows of
an epoch in which the cell is silent are out of its fit and out of its checks (`rows_not_in_fit`). Nothing is
judged: each table holds the statistic, its usual band and the counts it rests on. A cell whose fit is not
kept has one row in every table, with `why_no_check` and NaN statistics.

| Table | What it holds | Its assumption | What it cannot say |
| --- | --- | --- | --- |
| `residuals` | observed and expected spikes, rows, seconds and visits in the cells of each axis, the Pearson residual of a cell `(O - E) / sqrt(E)` against +/- 1.96, `in_model` where the model has a term on the axis. The axes: the lag from the nearest event of EVERY event set in the kernel's reach (on the kernel's 10 ms reading grid, one cell for the rows out of reach; the rows near two or more events counted), so a set the model has no kernel for shows its misfit; the two clocks on the series' clock cells, also by reward state; the reward state; the well; the epoch; the lag since the cell's own last spike in the bins its own history reads (1 to 75 bins, rows or lead-in, one cell for none). Every row of the cell's fit is in one cell of each axis or counted in `rows_in_no_cell` | independent rows and Poisson counts | which term is missing: a missing term shows on its own axis and on the axes that go with it |
| `calibration` | observed against expected in the deciles of the cell's predicted rate | as above | a misfit that is the same at every predicted rate |
| `cells`: dispersion | the Pearson statistic over the rows against `n_rows`, with the SD `sqrt(sum(1 / mu + 2))`; the rows with two or more spikes against the Poisson expectation `sum(1 - exp(-mu)(1 + mu))` | rows independent, `mu` known (the edf not subtracted); at 2 ms the Pearson terms are heavy-tailed, so the band is approximate | the second comparison shows the cost of a Poisson count per 2 ms row for a sorted cell, which has a refractory period: fewer double rows than the model allows |
| `cells`, `autocorrelation`: dependence | the time-rescaling test over the cell's rows joined end to end (KS statistic and its band `1.36 / sqrt(n)`, the rescaled intervals' autocorrelation at lags 1 to 50); the autocorrelation of the Pearson residuals over the pairs of rows of one piece at lags 1 to 75 rows (2 to 150 ms), band `1.96 / sqrt(n_pairs)` per lag and a Sidak band for the largest | the model is a Poisson count per row with a mean that depends on earlier rows, a point process whose intensity is constant over a row; each spike is placed at a seeded uniform draw within its row, so for a correct model the rescaled spikes are a unit-rate Poisson process at any rate and count per row (the rate series' bins are cut at each start and need no draw; the Haslinger correction is for at most one spike per bin) | a misfit within a row; the draw adds noise to the statistic |
| `by_epoch` | each kernel's lag axis in each epoch of the day apart | as `residuals` | the fit has one kernel for the day: a response that changes over the day shows as residuals of opposite sign in the epochs |

The reductions are those of `summaries` (cell -> day -> animal): `check_values` gives each cell's
statistics and whether each is outside its band as a value table of cells (`cell_values_by_day`: the share of
a day's cells outside a band), and `residual_curves` each grid axis's relative residual `O / E - 1` (SE
`1 / sqrt(E)`) as a curve table of cells (`cell_curves_by_day`: the mean residual curve over cells).

The choices that set what a number means (in the module docstring): a row near several events of a set is in
the cell of the nearest; a cell's silent epochs are out of its checks; the calibration's cells are each cell's
own deciles; the population residual curve is the relative residual.

How the checks behave (simulation; synthetic days of two epochs of 30 visits of 1.2 s, six cells at a median
of 10 Hz, every cell responding to the No SWR events; numbers printed by
`tests/analysis/replay_models/mpfc/test_mpfc_series_checks.py`): fitted with a model that holds the planted
terms (Q-kinds on B0), over 18 cell fits, 0.042 of the residual cells were beyond +/- 1.96, the dispersion
was 0.967 to 1.007 (in its band for all), the KS statistic beyond its band for 0 of 18 and the largest
residual autocorrelation beyond its band for 2 of 18. Fitted without the No SWR kernel (Q-lfp on B0), the
largest Pearson residual on the No SWR lags was 2.2 to 19.6 per cell (2.0 to 2.9 with the kernel). B0 on a
strong slow visit effect (20 visits of 3 s per epoch) had 0.12 to 0.77 of the arrival cells beyond +/- 1.96
per cell (0 to 0.08 with no visit effect). B0 on a strong own history (cells near 20 Hz) had a lag-1 residual autocorrelation of -0.026 to -0.055 (band
0.011) and the KS statistic beyond its band in 6 of 6 cells; the session base with the own history had -0.005
to 0.013 there and 0 of 6.

## Observed responses, with nothing fitted

`analysis/replay_models/mpfc/plain_responses.py` gives, per cell of a day and event set, on the rows the
models use:

- **The rate around the events** (`peri_event_rates`): at each 10 ms lag cell of the kernel's grid, the
  cell's spikes over the seconds of the rows at that lag from an event's start, over the set's events, with
  the events, the (row, event) pairs, the seconds and the spikes. A row near several events is counted at
  each. Also split by the event's reward state (that of its visit's row nearest its start); the two kinds are
  the sets `E_swr` and `E_noswr`.
- **The same around matched control windows** (`matched_windows`): one window per event, of the event's
  duration (its samples times 2 ms, `parameters.DECODE_SAMPLE_S`: an event's end is its last sample, so the
  duration is one sample more than its end less its start), at a row's left edge in the event's own visit,
  inside one piece of the visit's rows, overlapping no event of any set and no kernel window of one (each
  event's start - 250 ms to the later of its end plus one sample and start + 250 ms), nor the span of an
  event the analyzed-time rule dropped or of one left out for the cap or an active analysis exclusion, to its
  end plus one sample (`DayRows.dropped_windows`, or `dropped_windows` given; those events are in no set). The onset is drawn uniformly over the legal row edges from a stream keyed by the seed, the
  day, the set, the epoch and the event. An event with no legal window is counted and listed with its reason;
  the event side is given on all the events and on the matchable ones.
- **The reading** (`plain_differences`, `plain_curves`): the event rate less the control rate and their log
  ratio per lag, with +/- 1.96 standard errors from the counts, assuming each side's spikes at a lag are a
  Poisson count given its seconds and the two sides independent. A row counted at several events and a
  response that varies between events make the counts more variable than that: the band is narrow where events
  crowd or responses vary. No lag is dropped for few events. Reduced cell -> day -> animal by
  `summaries`.
- **Theta-phase modulation** (`theta_phase_modulation`): per cell of a day and epoch, a Poisson GLM on the
  cosine and sine of the theta phase over the running bins (`immobility.is_running`: a finite head speed
  above 4 cm/s; a bin with no speed is neither running nor still), theta phase set to NaN in excluded time (the
  design and its test are in `plain_responses.py`), keyed by the cell's day identity. No run stage computes
  it yet: the cohort file does not hold the epochs' time axis, head speed, excluded time, theta phase or the
  units' spike times (the lead, 2026-12-06: theta stays out of the stage for now).

**The `plain` stage** (`read_mpfc_series.py plain`; `stages.plain_piece`, `plain_tables`): one
piece per day, after the day's cohort piece, from the stored cohort file and with the run's seed (recorded):
`plain/<animal>__<date>/` holds `windows` (each event's matched window or why it has none), `window_counts`,
`rates` (each unit's rate per lag on the event side and the control side, by set, reward state and events
choice) and `differences` (`plain_differences`). The `summarize` stage, when every `plain` piece is ok (or
with `--allow-partial` any; none when the stage was not run), adds `plain_window_counts` and
`plain_curves__by_day`, `__over_animals` and `__spread_over_days`: `plain_curves` of the difference in Hz and
of the log ratio, reduced unit -> day -> animal as the fitted curves are
(`io.plain_summary_tables`). On the synthetic test day (one day, 3 units, 30 visits),
`curves_over_animals` over its 96 terms took 24 s of the 34 s the reduction took, with 20 draws.

The control windows: a window lies in the event's visit and in one piece of the series' rows; it keeps clear
of every event's kernel window as well as its span; each event's draw is its own seeded stream, so two events
may draw the same onset; the window ends by its piece's last row's right edge; windows are drawn for every set.

What it cannot say: the control's rows at long lags can reach rows within an event's kernel window (the
window's own onset is clear of every event by 250 ms, not its whole peri-window); where visits are crowded
with events, many events have no legal window, and the matchable events are then a selection (on the
synthetic days, 0.35 to 0.45 of the events had no window with four events in 1.2 s visits, none with one
event in 3 s visits).

## The held-out comparison

`analysis/replay_models/mpfc/comparison.py` compares the models on held-out visits, cell by cell.
It uses the pieces of the shared harness (`analysis/replay_models/series_comparison.py`) that fit a day fit of
many cells: the folds (`visit_folds`), the settings (`HeldoutSettings`), the comparisons (`Comparison`), the
reasons a gain does not exist, and the summary over days and animals (`gain_summary`, `day_spread`). The
harness's loop fits one model per unit and scores one record per unit; here a day's fit holds every cell, so
the loop and the gains are the mPFC module's own, under the same rules. Its module docstring is the
reference; in short:

- **Folds** (`day_folds`): in each epoch of a day the visits, in their order in time, are cut into blocks of 5
  consecutive visits and the blocks are dealt to 5 folds in turn; every row of a visit is in one fold, and an
  epoch of 5 visits or more has rows in every fold.
- **What a training row reads of a held-out visit.** The own history of every row reads the cell's observed
  spikes in the 150 ms before it on the day's history support, whatever fold those bins are in: a fold's
  training day holds the day's other rows as lead-in bins with their counts (`rows.keep_rows`), and a
  held-out row's columns are the day's (`OwnHistory.columns` at those rows), so a row's own history is the
  same on the whole day, on the training rows and on the held-out rows (tested). Only the outcome on the
  held-out rows is held out: a training row within 150 ms after a held-out visit's rows (visits that close
  are rare) reads their spikes as its history, as a kernel reads an event of a held-out visit; replacing the
  held-out counts that no training row reads leaves the training fit unchanged (tested). A kernel's columns read the events of
  the row's epoch within 250 ms, whatever their visit: a training row near a visit's edge can read an event that
  starts in a held-out visit. The events are observed covariates and are kept, as the rate series keeps the
  outcomes of earlier visits; only the cell's spikes are held out. `fold_boundary_counts` counts these pairs in
  both directions; on the synthetic days, whose visits are 3 s apart, there are none.
- **Training fits.** The training rows of a fold are made ready as a day of their own (`prepare_day`: the
  support rule of the epochs' baselines on them) and each model is fitted for all the cells at once
  (`fit_day`). The design's constants come from the training rows and are applied unchanged to the held-out
  rows (`design.design_at`): the curves' centering and constraints, a slope's scale, and a weighted
  kernel's centering constant, the mean of the weight over the set's events that reach a kept training row.
  The curves' log penalties are chosen again by REML on the fold's training rows (`penalties="reml"`, this
  series' default, the default of `series_comparison.HeldoutSettings`; the project lead's decision M19, 2026-12-02) with the
  run's choice and search (`heldout_scores(fit_settings=...)`), and the fold's fit takes nothing from the
  full-day fit, which has seen the held-out rows: each cell's search starts where a fit with no parent starts,
  at its own mgcv starting values, the same in every fold. (Until 2026-12-02 each fold's search started at the
  cell's full-fit log penalties; the interleaved iteration does not move a curve shrunk to its penalty's null
  space, so a kernel the full fit had shrunk flat stayed flat in every fold: in 140 of 140 fold fits on the
  assessment review's five synthetic days, against 117 of 140 from mgcv's starting values.) Under `"reml"` no
  full-day fit is read or fitted. Or the log penalties are held at the values the full-day fit chose (`"held"`,
  the rate and content series' default: each cell at its own, with the full fit's choice and search; one fit at
  fixed penalties per fold and model; on a synthetic day of 120,000 rows and 10 cells, with the pooled choice
  and the nested search, 4 s against 21 s for a REML fit of Q-event on B0, and 12 s against 188 s for
  Q-event). Under `"held"` the full fit has seen the held-out rows, so the stiffness is not held out and the
  leak favors the kernels and curves (measured below). The time of one fold's REML fit (10 cells, nothing
  planted, the e5 day of seed 31, fold 0, on 8 CPU cores): Q-event on B0 1.48 s from mgcv's starting values
  against 1.23 s from the full fit's; Q-event 19.8 s against 12.9 s.
- **Where a fold's search starts** (`heldout_scores(fold_starts=...)`, `FOLD_STARTS`; the heldout stage's
  `--fold-starts`). `"cold"`, the default: as above, each cell at its own mgcv starting values. `"parent"`, an
  option, off by default: the fold's models are fitted parents first and each child's search starts, cell by
  cell, at its log penalties in the fit of its parent model on the SAME fold's training rows, for the curves
  the two share (`fit_day(parent=...)`, the chain of the fit stage: B1's parent is B0, ..., Q-kinds' is B6,
  the question models' are theirs). Never from a full-day fit
  or another fold's, so nothing of the held-out rows passes through it (tested: arbitrary full-day fits change
  no score under either start). A model with no parent (B0), a model whose parent is not among the compared
  models (with `--models` a subset; with every compared model only B0), or one whose parent's fold fit the
  fitter refused, starts cold. Its known cost: the interleaved search does not move a curve that starts in
  its penalty's null space, so a shared curve that is flat in the parent's fold fit stays flat in the child's;
  the child's new terms start at their mgcv starting values and are free. Every score, gain, day gain and
  summary row carries `fold_starts`, `heldout_gains` refuses scores of two starts, and the heldout summary
  refuses fold pieces made with another start than its own `--fold-starts`; the settings tag (the folder) does
  not hold it, so a run folder holds one start's fold pieces at a time.
- **Progress.** As each model's fold fit and score finish, `heldout_scores` calls its `progress` with the
  day, the fold, the model, its place (k of N), the seconds of the fit and of the score (the fold's first
  model's score also builds the shared columns at the held-out rows), the cells fitted and those not
  converged; the heldout stage prints it as one line of the worker's log as it happens (`progress_line`, for
  example `a1/20200101 fold 0: model 9/10 joint: fit 315.5 s, score 0.5 s, 30 of 30 cells fitted, 0 not
  converged`) and stores the records in the fold piece's provenance (`model_seconds`), from which the cost per
  model is read afterward.
- **What a fold costs, per model** (one fold, fold 0, of a synthetic day: `validation.synthetic_days.day_rows(7, n_visits=30,
  visit_s=1.5, epochs=3, events_per_visit=4, n_cells=30)` with `every_effect` drawn, 67,500 rows, 30 cells;
  ten compared models; one CPU process on 8 shared cores, the machine under other load, so a model's seconds
  vary by about 30 % between runs; a scratch script that is not kept in the repository). Seconds of
  the fold fit, cold and parent start (the score took 0.2 to 1.6 s a model):

  | model | cold | parent | curves (cells x free blocks) | flat, cold | flat, parent | flat state differs |
  | --- | --- | --- | --- | --- | --- | --- |
  | B5 (starts cold in both) | 79 | 106 | 90 | 72 | 72 | 0 |
  | B6 | 87 | 88 | 120 | 74 | 78 | 4 |
  | Q-event | 89 | 95 | 150 | 87 | 90 | 7 |
  | Q-lfp | 92 | 93 | 150 | 92 | 95 | 7 |
  | Q-control | 138 | 111 | 180 | 111 | 114 | 7 |
  | Q-kinds | 118 | 106 | 180 | 109 | 113 | 8 |
  | Q-lfp-only | 143 | 116 | 210 | 129 | 136 | 7 |
  | Q-content | 183 | 117 | 240 | 147 | 150 | 7 |
  | joint | 316 | 239 | 390 | 236 | 244 | 10 |
  | joint without Q-content | 272 | 131 | 330 | 200 | 209 | 11 |
  | the fold | 1521 | 1205 | | | | |

  Measured before M36 and the decisions of 2026-12-03 16:40 PST, on the model set of then: Q-content had 4 kernels and the joint model 9 (now 8
  and 11), and the joint model and the "joint without" models were compared (now neither is; not measured
  since). Under cold starts the joint model and the one "joint without" model took 39 % of the fold (588 of 1521 s);
  a "joint without" model costs about as much as the joint model (272 against 316 s), so the 8 of the full
  set (4 on each base) are a large share of a fold (on the full base about four joint fits; not measured on
  the full set of 35 models). The parent start saved 21 % of this fold (most on the larger models: the "joint
  without" model 131 against 272 s), within the run-to-run noise for the small ones (B5, which starts cold
  under both, took 79 and 106 s). It left more curves flat (the known cost above): of the curves whose flat
  state differs, 56 were flat only under the parent start and 12 only under the cold one. The comparisons'
  cell gains moved little: per comparison, the median over the 30 cells of the absolute difference of a cell's
  gain per held-out spike between the two starts was 0.0001 to 0.008 standard errors of the mean gain over
  cells, the largest 0.03 to 1.1 (Q-lfp-only against Q-kinds); the means over cells differed by at most 0.05
  standard errors. In the window regions the largest differences were up to 2.2 standard errors outside
  the window and 8.2 for the joint model against the joint model without Q-content (one cell; that
  comparison's outside-window gain has an SE of 0.0004). On this day 83 % of the held-out rows are in the
  event window (4 events a visit of 1.5 s), so its two regions are less distinct than on the real days,
  where the events are sparser. The planted-leak guard (nothing planted, 10 cells, seeds 31 to 35, Q-event
  on B0 against B0; `test_with_nothing_planted_the_folds_own_choice_gains_nothing`) gave -0.00043 (SE
  0.00042, 50 cells) under both starts: B0 has no smoothness, so the kernel starts at its mgcv starting
  values under both. On the full base, where Q-event's parent B6 shares every curve (seeds 31 to 33,
  `guard.py`), the mean gain of Q-event over B6 was -0.00127 (SE 0.00114, 30 cells) cold and -0.00126 (SE
  0.00114) parent.
- **What a fold computes and the score does not read.** A fold fit's final step fits each cell at the chosen
  log penalties (needed: the score reads its coefficients) and, from that fit's `A`, the covariance, the edf
  per block and the REML score (`responses.summarized`, no pass over the rows), then rotates the covariance
  back (`response_fits`) and keeps `in_null_space` and `at_boundary`. The score reads none of these. On the
  day above they took 10.7 s (summaries, 10 calls, the first with the compilation) and 0.8 s (the rotation)
  of the 1521 s fold, under 1 %. Neither `fit_day` nor the fitter has a way to skip them; an option
  (`summaries=False` through `fit_day`, `select_response_penalties` and `per_response.select_per_response`'s
  final `_fit_each`) would save about that share on the CPU; it is not built. On the card the covariance
  array is cells x P x P (the joint model, P = 325, 166 cells: 140 MB), small beside the fit's working
  memory.
- **The held-out rows' time since arrival** (`comparison.clamp_arrival`): before any model reads them, a
  held-out row's time since arrival is clamped at the largest of the day's training rows in the fold, the
  rate and content series' rule (`series_comparison.clamp_arrival_to_training`, the day as the unit of the
  fit): past the last training row the arrival curve is held by its penalty alone. The score rows count,
  per epoch and fold, the rows clamped and the largest clamp (`n_arrival_clamped`, `max_arrival_clamp_s`).
- **The score.** Per cell, epoch and fold: the Poisson log likelihood of the cell's held-out rows with the
  offset (with `-log y!`), summed, at the training fit's linear predictor. The predictor includes the cell's
  own-history columns computed from its observed spikes: each held-out row is predicted given the cell's real
  spikes in the 150 ms before it (rows or lead-in bins). That is a one-step-ahead prediction, not a prediction of a whole
  held-out visit simulated from the model. A cell is not scored where its training fit is not kept ("training
  fit failed", with the fitter's status: for example a cell with no spike on the training rows, or a cell
  whose smoothness search on the training rows did not converge, with the search's reason), where it has no
  spike in an epoch's training rows (no baseline there), or where the epoch is not in the training fit; a day fit
  the fitter refuses leaves that model and fold unscored for every cell. The other cells, models and folds go on.
- **The event window** (`event_window`, the columns `..._event_window` and `..._outside_event_window`). Each
  score is also split in two regions: the held-out rows whose center lies strictly within 250 ms (the kernels'
  reach, `KERNEL_HALF_WIDTH_S`, the rule of `kernel_pairs`) of the start of at least one event of any set of
  `rows.EVENT_SETS` (their union, each set at its own start column: `E_swr@lfp` at its ripple), and the
  other held-out rows. Per cell, epoch, fold and model the scores hold each region's rows, held-out spikes,
  held-out seconds and log likelihood (`n_rows_event_window`, `n_spikes_event_window`,
  `held_out_s_event_window`, `log_likelihood_event_window`, and the same `..._outside_event_window`); the two
  add up to the totals (rows and spikes exactly, seconds and log likelihood to rounding; tested). From them
  `heldout_gains` gives each region's gain in nats, per held-out spike in the region
  (`gain_per_spike_event_window`, `gain_per_spike_outside_event_window`) and per second; `day_gains` the day's
  pooled gain there (the summed gain in nats there of the units with a gain, a unit with no held-out spike in
  the region among them, over their summed held-out spikes there; so the two regions' nats add up to the day's,
  tested), their number, and the share above zero of the units with a value per spike there, beside the day's value;
  `animal_gains` the same over an animal's units of every day; `gain_summary` their summary over the animals (`gain_per_spike_event_window_estimate`, `_low`, `_high`,
  `_n_animals_positive`, `_n_units`, and outside). The present columns keep their names and values. What the
  window is: fixed by the kernels' reach, not chosen after looking at the gains; defined from the event times,
  which are covariates, never from the spikes; the same rows for every model and comparison of a day (a
  model's own kernels may reach only part of it: Q-event's reach is the `E_nonlocal` events', inside the
  window of the LFP's events too); a row counts once however many events are near. What it says: for two
  models that differ only by event kernels, the gain in the window is the gain where a kernel can act, per
  held-out spike there (not diluted, as the gain per spike over all rows is, by the spikes no kernel
  reaches); the gain outside it should be near zero, a check that a kernel does not disturb the rest
  of the model (through the shared curves' fit). It is not a test of a response at a given lag, and with
  per-spike scaling a cell with few spikes in the window has a noisy value.
- **The gain** (`heldout_gains`): the larger (for a rival, the first) model's held-out log likelihood less the
  other's, per cell, summed over its session-folds (one epoch, one fold) that have a gain under the shared rule:
  both models scored, the larger model's training fit has each own term (for a rival, each model each of its
  own), and each term of both in both fits or in neither; else no gain, with the reason. It is given in nats,
  in nats per held-out spike (`gain_per_spike`, the default) and in nats per held-out second
  (`gain_per_second`). Per spike is the default: it is the rate and content series' scale (nats per held-out
  event, the event one count of the outcome); per second is the gain per unit of time, which grows with the
  rate.
- **The comparisons** (`COMPARISONS`, `comparison_table`), on the full base and on the session base: each step
  of the base (once); Q-event against its base; the headline rival, Q-event against Q-lfp; its three sources,
  Q-control against Q-lfp, Q-lfp-only against Q-kinds, Q-kinds against Q-lfp-start; Q-kinds against Q-event;
  Q-kinds against Q-lfp, the second rival; Q-content and Q-reward each against Q-kinds. The joint model and
  the matched-count control are in no comparison: the "joint without one term" models are gone (the project
  lead, 2026-12-03 16:40 PST, "9. Remove"), and the content weights are compared together, Q-content
  against Q-kinds ("8. Three together first"; since M44 the five content weights, since 2026-12-12 by place:
  `current`, `near_well`, `near_trunk`, `far_trunk` and `rec`, together); and the place models (2026-12-11): Q-place against Q-kinds
  and Q-place-content against Q-content. Q-place against Q-kinds is nested (Q-place adds the
  place-difference terms). Q-place-content against Q-content is read as nested, not as a rival, with the
  terms of the smaller model that the larger holds in another form named (`Comparison.replaced` of the
  shared `series_comparison`): Q-content's two `far_trunk` kernels, which Q-place-content holds in the
  place-difference term, `g` and the `near_trunk` kernel (above). A replaced term is the smaller model's own: a session-fold where it is out of the smaller model's
  training fit has no gain, with the reason (`heldout_gains`). A comparison of two models whose terms are not nested is a rival (Q-kinds against Q-event and
  against Q-lfp-start among them): its value is the first model's log likelihood less the second's, not the gain
  of a term. Each row of the tables carries its role (`ROLES`) and base.
  One gain is not in the stage's tables: Q-place-content against Q-place on the full base
  (`COMPARISONS_FROM_SCORES`; nested, every term of Q-place is a term of Q-place-content), what the content
  weights add to the arm, the other half of Q-place-content against Q-content. The stage scored both
  models, so a reader makes the gain from the stored scores with the same functions
  (`io.heldout_summary_from_scores`, through `run_reader.read_run(heldout_from_scores=...)`); no model is
  fitted. The mpfc summary reads it (`series_heldout_relation_beyond_place`); no figure draws it.
- **The reduction** (`animal_gains`, `gain_summary`), at the animal unit of the rate and content series'
  held-out summaries (the lead, 2026-12-04: "For the held out gain, can we use what we've been doing for the
  other figures?" and "are we computing those intervals the same way as the rest of the paper?"): an animal's
  value is its pooled gain over its units with a gain (a finite gain in nats and no reason of no gain) on all
  its days, each unit once: in nats the sum of their gains, per held-out spike (or second) that sum over the
  sum of their held-out spikes (or seconds), as the rate and content series' animal unit sums the gains of its
  session-folds over its held-out events. The sum holds a unit with a gain in nats but no held-out spike,
  which has no gain per spike of its own (counted in `n_cells_in_sum_without_value`), so the animal's value is
  the same sum of nats on every scale. A unit is thus weighed by its spikes, and a day by its units' spikes:
  one unit, or one day, with few spikes and a large held-out loss does not set the animal's value, as it could
  in a plain mean of per-unit or per-day values. Beside it stand the share of the units with a value of their
  own with a positive gain (each unit's own gain, a per-unit statistic), the units without a value of their own
  counted by reason, and `n_days`; then the shared summary at the animal (`fit_by` `"animal"`: the mean over the
  animals with the plain t interval over them, `shared_statistics.animal_mean_interval`; `n_days`,
  `n_sessions` and `day_p` are NaN there; the number of animals with a positive gain), for the gain, the share
  and each region. The same pooled value per day (`day_gains`) is kept as a table for the spread over the days
  of an animal; until 2026-12-04 the summary was at the day unit (an animal the mean of its days' values, the
  nested bootstrap over days within animals).

The directions with a minority of responders (simulation numbers, made before `lfp_truth` was paired with
`nonlocal_truth` and before each fold's search started at mgcv's starting values; `m17_evidence.py heldout`: 10 cells,
each responding with probability 0.3, median size 1, Q-event, Q-lfp and Q-control on B0, held penalties,
seeds 31 to 35; mean gain per held-out spike over the cells of the five days, its SE over cells):

| scenario, comparison | per cell: responders | per cell: non-responders | pooled: responders | pooled: non-responders |
|---|---|---|---|---|
| `nothing`, Q-event against B0 | - | +0.0006 (0.0002, 50) | - | +0.0002 (0.0001, 50) |
| `nonlocal_truth`, Q-event against B0 | +0.084 (0.023, 13; all > 0) | +0.0007 (0.0002, 37) | +0.079 (0.023, 13) | -0.0036 (0.0010, 37) |
| `nonlocal_truth`, Q-event against Q-lfp | +0.057 (0.015, 13; 12 > 0) | +0.0005 (0.0002, 37) | +0.057 (0.016, 13) | -0.0012 (0.0012, 37) |
| `lfp_truth`, Q-event against Q-lfp | -0.125 (0.066, 15; 14 < 0) | -0.0004 (0.0008, 35) | -0.125 (0.068, 15) | +0.0020 (0.0015, 35) |
| `noswr_only`, Q-control against Q-lfp | +0.032 (0.011, 11; all > 0) | +0.0015 (0.0007, 39) | +0.027 (0.010, 11) | -0.0007 (0.0005, 39) |

The timing source (Q-kinds against Q-lfp-start) reads something only when the lead of a ripple over its
event varies from event to event: with the synthetic days' constant 20 ms the gain was within +/-0.0005 under
both truths. With each SWR event's ripple lead drawn uniform over -40 to +80 ms
(`validation.synthetic_days.day_rows(ripple_lead_s=...)`; 6 cells all responding, B0, each fold's own choice; simulation
numbers from a scratch script that is not kept in the repository), the day mean gain of
Q-kinds over Q-lfp-start per held-out spike was -0.017 and -0.0015 under `lfp_truth` (seeds 31 and 32; 2 and
1 of 6 cells above 0) and +0.010 and +0.002 under `nonlocal_truth` (4 of 6 cells above 0 on each); the
headline rival on the full base B6 (constant lead), Q-event against Q-lfp, +0.047 and +0.011 under
`nonlocal_truth` (6 and 5 of 6 cells above 0) and -0.037 and -0.0066 under `lfp_truth` (2 and 1 of 6). The
`lfp_truth` numbers are with its responses paired with `nonlocal_truth`'s (the same cells, sizes, peaks and
widths); before the pairing, with other cells responding, they were -0.040 and -0.081 (timing) and -0.116
and -0.170 (B6). The tests
`test_with_jittered_ripples_*` and `test_on_the_full_base_*` check these directions on seed 31. The real
spread of a ripple's lead over its event is not measured yet.

Every direction holds for the responders under both choices. With nothing planted, each cell's own choice
leaves a small positive mean gain over the cells (+0.0006 nats per spike; on 2 of the 5 days above twice its
SE over the day's 10 cells), where the pooled choice, which shrinks every kernel flat, leaves +0.0002. The
cause is the held penalties: each cell's log penalty was chosen on rows that include its held-out rows. With
the penalties chosen again in each fold (`"reml"`, the same five days, Q-event on B0 against B0, each cell's
own choice) the day means were +0.0003, -0.0001, -0.0004, -0.0006 and +0.0006 (mean -0.0001) with each fold's
search started at the full fit's log penalties, against +0.0009, +0.0005, +0.0005, +0.0005 and +0.0009 held
(mean +0.0006), at about 1.6 times the time. This is why `"reml"` is this series' default. With each fold's
search started at mgcv's starting values, as now (the assessment review's E5, 10 cells, seeds 31 to 35,
nothing planted), the day means are +0.00031, -0.00013, -0.00225, -0.00062 and +0.00055 (mean -0.00043),
against +0.00031, +0.00048, -0.00035, -0.00030 and +0.00056 (mean +0.00014) started at the full fit's
(`test_with_nothing_planted_the_folds_own_choice_gains_nothing` checks the mean over the 50 cells is not above
zero by more than its standard error). The table above was made with held penalties; the gains of the responders are two
orders larger.

What the comparison cannot say:

- A gain is a better one-step-ahead prediction of held-out visits of the same day. It does not say the cell
  responds to the events (that is the kernel's reading) nor that the model would predict another day.
- A rival's value says which of two descriptions predicts better; it is not the gain of a term, and the two
  models need not have the same flexibility.
- Under `"held"` penalties (not the default here) the kernels' stiffness has seen the held-out rows.
- Each cell's kernel is as smooth as that cell's own data allow: a weak responder's kernel can be shrunk flat,
  so a small gain for a cell is not evidence that the events do not matter for it.
- The choices listed in the module docstring set what a gain means: events of other visits kept in a row's
  kernel; the training events' centering of a weighted kernel; the observed spikes in the own history; under
  `"reml"` with the pooled choice only, a gain kept when the two models' choices rest on different cells (each
  score carries `n_cells_in_choice`); the day's value the pooled gain of its units (weighed by their spikes).

## How to run

The series runs on the rate series' runner as a third family, `mpfc` ([rate_series.md](rate_series.md), "How
to run": the run folder, the response `real` or `simulated:<scenario>:<seed>`, the pieces' status, claims,
resume and failure rules, `--overwrite`, `--allow-partial`, the code state and the provenance apply as they
are). The family has no kinds (the two event kinds are terms of one model) and its unit of fit is a recording
day. A run is one folder, `<data root>/replay_content/models_mpfc_series/<run id>__response-<response>/`
(`paths.mpfc_series_root()`); the family's entry is `FAMILIES["mpfc"]` of the shared runner, registered by
`analysis/replay_models/mpfc/family.py` with the plan, cohort and fit stages; the read, summarize,
held-out and checks stages are in `stages.py` beside it, and the scripts below run them.
`real` is refused without `--allow-real-response`, at the plan and at every stage, and on a dirty tree.

| Stage | Script | One piece | Writes |
| --- | --- | --- | --- |
| `plan` | `fit_mpfc_series.py` | the run | `run.json`: the response; for a simulated response, the cells' nuisance values (`settings.nuisance`: `--nuisance author`, the default, the author's values of `simulation.Nuisance`, or `measured`, `simulation.MEASURED`: the rate distribution measured on the 2,648 real day-cells, median 1.68 Hz, SD of the log rate 1.71, SD across a cell's epochs 0.244); the smoothness choice and search (`settings`: `--choice` `per_response`, the default, or `pooled`; `--search` `interleaved`, the default, or `nested`; `--finish` for the exact search after the interleaved one, whose answer alone is the default; a plan without them is refused at the fit); the recording days (the epoch register's analyzed epochs of the NWB files with curated cortical sorting, the database read only; 11 days, 74 epochs now; a day's epochs the register leaves out are in `not_analyzed` by reason); the models (default every model of `MODELS` and `VARIANTS`, with their terms); the cells (`settings`); the visit rules' settings (`settings`: `visit_time_cap_s`, `arrival_range_s` and, when chosen or while a run of them is pinned, `analysis_exclusions`, as the rate and content series' plans hold them, `series_runner.plan_settings`; a plan without the cap or the range is refused at the cohort, `family.visit_settings`); the record of the rules (`rules`: `analysis_rules.analysis_rules` of these settings; the cohort, fit and held-out stages refuse to continue a run under other rules, `series_io.require_current_rules`); the input tables' hashes; the session cache's record with the rules of its visits and the decode frames' record; the code |
| `cohort` | `fit_mpfc_series.py` | a day | `cohorts/<animal>__<date>.cohort.json` and its parts ("The store of a cohort and a fit" below): `format` (`family.COHORT_FORMAT`, `mpfc_cohort_8` since the stored format meets the next run's day: no longer `len`, the day holds the matched-count sets among its event sets and `rec`'s center in the header, M44; `mpfc_cohort_9` since the events carry the weights by the content series' places, `current`, `near_well`, `near_trunk`, `far_trunk` and `rec` over the visited far wells (the lead, 2026-12-12), no longer by role (`cur`, `prev`, `trunk_cur`, `trunk_oth`); a cohort of another format, or of the store of pickles, is refused by every stage that reads it, and the cohort stage is run again), the day's `DayRows` (rows, cells, counts on the rows and on the lead-in bins, event sets) restricted to the run's cells, with `counts` (`real`: the units' spikes counted on the rows and the lead-in bins from the one read of the units; or `drawn`), `cell_choice` and the units read; the windows the analyzed-time rule dropped and those of the events left out for the cap or an active analysis exclusion, each with its reason (`DayRows.dropped_windows`: those events are in no event set) and, per epoch, `dropped_reach` (also in the provenance as `dropped_events_reaching_rows`; `rows.dropped_reach`): the dropped events (all, and `by_reason`), those whose kernel window (start - 250 ms to the later of the end plus one sample and start + 250 ms, the end being the event's last sample; a row in it when its center is strictly inside) covers at least one of the day's rows, and the rows and seconds inside such windows, which the models treat as free of events (the rows before the support rule of the epochs' baselines; a file made before the count, or a day without its dropped windows, reads `not recorded`, `family.dropped_reach_of`); for a simulated response the counts drawn on the real rows and lead-in bins (`draw_response`) and `truth/<animal>__<date>.parquet`, `.cells.parquet`, `.population.parquet` (`truth_table` of every planned model but B0, over the rows the fit keeps) |
| `plain` | `read_mpfc_series.py` | a day, after its cohort piece | `plain/<animal>__<date>/`: `windows`, `window_counts`, `rates`, `differences` of the day's units (`stages.plain_tables`: `plain_responses.matched_windows` with the run's seed, clear of the dropped events, `peri_event_rates`, `plain_differences`); the provenance records the cohort file, the seed and the dropped windows (`n_dropped_windows`, or `not recorded`). No theta-phase modulation |
| `fit` | `fit_mpfc_series.py` | a day and model | `fits/<animal>__<date>__<model>.fit.json` and its parts (`io.save_day_fit`; "The store of a cohort and a fit" below; the records, one `FitRecord` per cell, are `DayFit.records()` of the fit read back, not a file); each cell's search starts from its log penalties in the parent model's stored fit of the same day when the plan fits the parent (a variant's parent is in its own chain), with the plan's choice and search; the provenance records the parent, the search (its choice, method, start, rounds and cells converged) and the device's memory limit the fitter sizes its chunks to (`device_bytes_limit`, None on a CPU; the chunk sizes it chose are not recorded: the fit does not carry them). With `--collinearity measure` (the default; `skip` is refused for the real response) the day's design's collinearity is measured once for the day and model (`design.design_collinearity`: mgcv's concurvity on the shared columns at unit weights, each epoch's baseline projected out first; the own history, each cell's own columns, is not measured, nor `observed`, which reads a cell's coefficients) and stored on the fit (`DayFit.collinearity`): every cell's record holds it in `collinearity` (term -> `r2` and `vif`, or `worst` and `estimate`, the rate and content series' form), with `model_settings["collinearity_pairs"]` (each weighted kernel against its set's unweighted kernel and each other weighted kernel alone) and `collinearity_rule`; the provenance records `collinearity` and `collinearity_seconds`. A fit with `skip`, or stored before, has empty records' `collinearity` |
| `read` | `read_mpfc_series.py` | a day and model | `readings/<piece>/`: `cells` (with each cell's search), `penalties` (one row per cell and block), `design`, and those the model has of `kernel_curves`, `kernel_difference_curves`, `own_history_curves`, `clock_curves`, `simple_values`, `peak_times`, each with `why_no_value` |
| `summarize` | `read_mpfc_series.py` | the run | `summaries/`: every reading table in one table; per curve table `__by_day` (mean and SD over the day's cells), `__over_animals`, `__spread_over_days`; `responding_cells`, `responding_share__*`, `peak_times__*`, `simple_values__*`, `penalty_states__*` (per curve, the cells at the flat state and the quartiles of their log penalties); `beside_variants/<table>__<model>`; `cell_counts`; for a simulated response `truth__cells` (each cell's estimate, bands and truth), `truth__population` (each day's mean, SD and share of responding cells beside the truth over the day's cells) and `truth__responses` (each cell's response class and peak beside the truth); `errors.json`. With `read_mpfc_series.py --min-rate-hz <Hz>` (default none: every unit) every table is over the units whose firing rate over their day's rows (the cohort file's counts per second of rows, `io.day_cell_rates`) is at or above it (`summary_tables`' `min_rate_hz`, `units_at_rate`), `units_below_rate` counts per day the units read, kept and left out (with their ids), and each table's provenance records `min_rate_hz` and the units left out per day. Such a summary is a piece of its own: its tables go to `summaries__min_rate_<value>hz/` (the value as Python writes the float, `stages.rate_tag`, which reads back to it) and its status to `pieces/summarize__min_rate_<value>hz/`, so `summaries/`, which the reported values and Figure 7 read, is never replaced by it, and the default summary's piece is not counted as done by it. When the `plain` stage ran, the summary also holds `plain_window_counts` and `plain_curves__by_day`, `__over_animals`, `__spread_over_days` |
| `heldout` | `assess_mpfc_series.py` | a day and fold; under `held` also a day and compared model the plan does not fit | a fold piece: `heldout/<settings>/<animal>__<date>__fold<k>.parquet`, `comparison.heldout_scores(..., folds=[k])` of the compared models (`--models`, default every model a gain reads) with `--n-folds` (5, the number of fold pieces per day), `--block-visits` (5) and `--penalties` `reml` (the default: no full-day fit is read, each fold chooses with the plan's choice and search) or `held`, and `--fold-starts` `cold` (the default) or `parent` (this script's own option; recorded in the scores and the provenance); the folds are cut from the whole day with the same rotation (starting at 0 on every day) whichever fold a piece scores, so the day's fold files put together are the day's scores. One log line per model as its fold fit and score finish, and the per-model seconds in the provenance (`model_seconds`). Under `held` each full-day fit, whose penalties the folds hold, is the run's stored fit where the plan fits the model, else made once per day by a full-fit piece, `heldout/<settings>/full_fits/<animal>__<date>__<model>.fit.json` (`io.save_day_fit`; read back fully checked, `io.load_checked_day_fit`; a model the plan leaves out; started from its parent's full-day fit when the parent is compared), which the day's fold pieces wait for; the fold piece's provenance lists those models (`fitted_here`) |
| `heldout_summary` | `assess_mpfc_series.py` | the run | `heldout/<settings>/summary/`: `scores` (the fold pieces' scores, a day's folds in fold order), `gains` (`heldout_gains` of the comparisons whose two models were scored), `day_gains`, `animal_gains`, `gain_summary` (nats per held-out spike: each day's and each animal's pooled gain over its units; the summary is over the animals' values, the plain t interval over the animals); a day enters with every fold piece read or not at all (with `--allow-partial`, a day with a fold piece not ok is left out whole, `partial` set, and named in the provenance's `days_left_out`) |
| `checks` | `assess_mpfc_series.py` | a day and checked model (B6, Q-kinds and joint on both bases, among the plan's) | `checks/<piece>/`: `checks.day_checks`' `cells`, `residuals`, `calibration`, `autocorrelation`, `by_epoch`, and `check_values`, `residual_curves`; the stored fit is read fully checked on the cohort piece's day (`io.load_checked_day_fit`: its design built again with the stored transforms, then the names and bases, the support, the pieces left out and the column sums compared) |
| `checks_summary` | `assess_mpfc_series.py` | the run | `checks/summary/`: every table in one, `check_values__by_day` and `__over_animals`, `residual_curves__by_day` and `__over_animals` |

The pieces. The fit pieces are ordered by the model's depth in the plan's parent chain, then the day, then
the table's order. A child model's fit piece depends on its parent's fit piece of the same day when the plan
fits the parent (`Family.depends_on`, `family.depends_on`): the shared worker loop runs it only when the
parent's piece is `ok`; while the parent is still to run in this worker or runs in a live worker, the worker
takes other pieces and comes back to it; when the parent failed, has not run with no worker holding it, or
its worker is gone, the child fails with a message that names the parent piece (`it depends on
fit/<animal>__<parent>__<date>, which failed: ...`). Each worker keeps the last day it made ready
(`prepare_day`) and takes next a free piece of that day (`Family.affinity`, keyed by the day), so a worker
alone makes each day ready once (on the small simulated run of the tests, 3 models on 2 days: 2 times, against
4 when the worker took the pieces in their order; with two workers 4, against 5). The held-out stage's fold
pieces depend on the day's full-fit pieces (none under `reml`).

The cells. By default every cell of a day is fitted. `--cells-per-day N` fits N cells of each day spread
over their firing rates (the cells ordered by their real spikes per second of the day's rows, cut into N runs
of near-equal length, one cell drawn from each with `--cells-seed` and the day; `io.choose_cells`),
and `--cells <nwb>:<id>,<id>` the ids given. The choice is made once, at the cohort stage, recorded in the
cohort file and its provenance, and every later stage reads those cells. Each cell chooses its own
penalties, so a cell's fit does not depend on which other cells are fitted (under the pooled choice it
does). A drawn cell's counts do not
depend on which other cells are drawn.

A small simulated run on the CPU (from the repository root, the data root set):

```bash
M=scripts/replay_models/mpfc
python $M/fit_mpfc_series.py plan --run-id try1 --response simulated:every_effect:1 \
    --days chimi20200223_.nwb --cells-per-day 8 --models B6 Q-kinds "Q-kinds on B0"
R=Processed-Data/replay_content/models_mpfc_series/try1__response-simulated-every_effect-1
python $M/fit_mpfc_series.py cohort --run-dir $R
python $M/read_mpfc_series.py plain --run-dir $R
taskset -c 0-3 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    python $M/fit_mpfc_series.py fit --run-dir $R --device cpu
python $M/read_mpfc_series.py read --run-dir $R
python $M/read_mpfc_series.py summarize --run-dir $R
python $M/assess_mpfc_series.py heldout --run-dir $R --models "Q-kinds on B0" "Q-event on B0"
python $M/assess_mpfc_series.py heldout_summary --run-dir $R --models "Q-kinds on B0" "Q-event on B0"
python $M/assess_mpfc_series.py checks --run-dir $R
python $M/assess_mpfc_series.py checks_summary --run-dir $R
```

A full run on several cards, with the shared launcher (it prints each stage's pieces and workers; `--go` starts
it in tmux; one command can hold several stages, run in order):

```bash
L=scripts/replay_models/launch_series.py
python $L --run-dir $R --stages cohort --workers 4 --cores-per-worker 4 --go
python $L --run-dir $R --stages fit --gpus 2 3 --workers-per-gpu 2 --go
python $L --run-dir $R --stages plain read summarize checks checks_summary \
    --workers 8 --cores-per-worker 4 --go
python $L --run-dir $R --stages heldout heldout_summary --gpus 2 3 --workers-per-gpu 2 \
    --mem-fraction 0.45 --go
```

The held-out stage with two workers a card: `--workers-per-gpu 2 --mem-fraction 0.45` (the measured peak of one
fold worker on an A100 was 30 GB of 80). The launcher does not pass `--fold-starts`, so its workers run the
default cold starts; a run with parent starts calls `assess_mpfc_series.py heldout ... --fold-starts parent`
(and `heldout_summary` with the same option) directly.

The fit and held-out stages' workers take the launcher's `--device gpu --gpu <card> --mem-fraction` (and
`--workers-per-gpu`), and each stage sets its worker's device from them (`start_stage`); the summary stages,
one piece each, run on the CPU. The held-out stage has one piece per day and fold (55 for 11 days and 5
folds), so its workers share the folds of a day as they come free, each fold on whichever card's worker takes
it. The launcher passes a held-out setting only when it is given one, so the stage takes the shared default
(`series_comparison.HeldoutSettings`: `reml`) otherwise; `--penalties held` adds the full-fit pieces, one per
day and compared model the plan does not fit.

A run folder made before the held-out stage was cut by fold has one score file per day,
`heldout/<settings>/<animal>__<date>.parquet` (every fold of the day's scores, the same rows as the fold
files put together) and per-day piece status files, `pieces/heldout__<settings>/<animal>__<date>.json`; the
stage now plans fold pieces, so it neither reads those files nor counts them as finished (a run again of
the stage writes the fold files beside them, and `manifest` counts the fold pieces). Its summary tables have
the same columns as now. Its provenance names the truth as one pattern for every piece
(`truth/<animal>__<session_date>{,.cells,.population}.parquet`) where a piece now names its day's three
files. The fit, read, summarize and checks pieces and files keep their names.

What is stored. A fit file is the `DayFit` whole but its shared design matrix (rows times shared columns),
which no reading reads: each cell's coefficients and covariance (float64, cells x P x P), the statuses and
reasons, each cell's log penalties with `at_boundary` and `in_null_space` (cells by blocks), the search
(`DaySearch`), the cells in the choice and the grid, the
silent epochs, the design's column names by term, its penalty blocks and the terms left out. Its size is
about 0.4 MB plus 8 P^2 bytes per cell: P is 325 for the joint model on chimi 2020-02-23 (845 KB a cell, 140
MB for the day's 166 cells), 4 to 220 for the others (`build_day_design` on the real rows). Summed over the
28 models, a full run of the 11 days' 2,650 cells is about 12.7 GB of covariances (the covariances in float32
would halve it; not done). A cohort file of chimi 2020-02-23 (1.08 million rows) with 8 cells is 263 MB and
is read in 1.9 s; the counts add one byte per row and cell (178 MB for its 166 cells), and the lead-in about
10 % more bins and their counts (measured before the lead-in was stored; not measured since).

The cost of the cohort stage, measured on 2026-12-02 for chimi 2020-02-23 with 8 cells and
`simulated:nothing:0` on 8 shared CPU cores: 59 s and 3.6 GB peak memory (the canonical tables 5.6 s, the
units from the database 17.5 s, the epochs' inputs 4.7 s, `day_rows` 9.0 s, the draw 7.7 s, the truth of 27
models 6.6 s). The plan takes 13 s. The fit stage's cost is not measured here.

A stored fit of another format than the current one (`io.FIT_FORMAT`), or of the store of pickles, is
refused by `load_day_fit`: the day is fitted again.

**The store of a cohort and a fit.** Neither is a pickle
([the stored-fits design](design/2026-12-06-stored-fits-without-pickles.md)); every part is named
`<stem>.<part>` beside its header, and the header holds each part's sha256, which a reader checks before it
reads the part. The JSON parts are standard JSON (a float that is not finite is the string `"NaN"`,
`"Infinity"` or `"-Infinity"`, `stored_pieces.NON_FINITE`).

| File | Holds |
| --- | --- |
| `cohorts/<animal>__<date>.cohort.json` | `format`, the run's settings (`settings`: every field, `series_io.settings_entry`; the day is made ready with them, never with the code's defaults, `family.prepared_day`), the record of the rules it was made under (`rules`: `analysis_rules.analysis_rules` of its settings, [the rules record](design/2026-12-10-rules-record.md); a header without it or without its settings, or whose two disagree, is refused, `series_io.check_rules_selection`), the cohort record (`fields`: `cell_choice`, `read`, `counts`, `dropped_reach`, and for a drawn response `nuisance` and `n_at_max_count`), the day's counts by epoch (`left_out`, `event_counts`), every file the header owns under `parts` (part name -> `file` and `sha256`, the form of a fit's header), and which part is what: `tables` (table name -> part), the event sets as an index (`event_sets`: each set's name and part, in the day's order) and `arrays` |
| `.cells.parquet`, `.rows.parquet`, `.lead_in.parquet`, `.dropped_windows.parquet` | the day's tables as they are (index and dtypes kept; `dropped_windows` only when recorded) |
| `.event_set_<k>.parquet` | the event set `k` of the index |
| `.arrays.nc` (cohort) | `counts(row, cell)` and `lead_in_counts(lead_in_row, cell)` in their integer type (`uint8` in every cohort made by the cohort stage), zlib, one cell per chunk |
| `fits/<animal>__<date>__<model>.fit.json` | `format` (`io.FIT_FORMAT`), `family` (`mpfc`) and `family_digest` (the digest of `models.ALL_MODELS`, `series_io.models_digest`: a fit made with another table of models is refused), `kind`, the model's entry (name, layer, question, terms, parent; its terms must be the table's now), `day`, `settings` (`series_io.settings_entry`: a read builds the design with these, `series_io.settings_from_entry`), `rules` (its cohort's record of the rules; a header without it, or whose selection disagrees with its settings, is refused, and a fit read with a cohort of other rules is refused: they are not one run's), `n_units` (the cells) and the parts |
| `.units.parquet` | one row per cell: `cell_id`, `status`, `why_not_fitted`, `set_aside`, `search_reason`, `interleaved_stop` (empty where none), `in_choice`, `grid_cells`, `silent_epochs` (JSON) |
| `.arrays.nc` (fit) | `cell_id`, `coef_name(column)`, `beta(cell, column)`, `covariance(cell, column, column_2)` (float64, one cell per chunk), `rho`, `at_boundary`, `in_null_space` (`cell, block`), `edf(cell, edf_term)`, `n_iter`, `newton_decrement`, `n_spikes`, the search's `converged`, `n_steps`, `n_evaluations`, `n_iterations`; the design's transforms (`kernel_constraint`, `curve_rotation(curve, curve_row, curve_column)` and `curve_eigenvalues`, padded with NaN to the largest curve, each curve's size in `search.json`, `own_constraint`, `own_eigenvalues`); the column sums (`shared_sum`, `shared_sum_abs` per shared column; `own_sum`, `own_sum_abs` per cell and own column) |
| `.search.json` | the search's scalars; the penalty blocks (name, term, columns, held, the design's log penalty, the fit's `penalty_set`); `n_own`, `term_columns`, the curves (name, size, columns), the shared terms' bases (`base_basis`, the pooled design's `basis_record()`) and standardizations, `left_out`, `support`, `kernel_counts`, `terms_left_out`, `edf_terms`, `cell_terms_left_out`, `rows_dropped`, `sessions`, `n_rows`, `n_visits`, `collinearity` |

Each output has its provenance sidecar (`<stem>.cohort.provenance.json`, `<stem>.fit.provenance.json`).
A rerun of a piece removes every part: a header owns itself, every file under its `parts` and its
provenance sidecar (`runs/series_pieces.py`).

How a fit is read. The design is not stored: `io.load_day_fit(path, prepared)` takes the day's stored cohort
made ready (`family.prepared_day`) and builds the design again with the stored transforms
(`design.build_day_design(model, prepared, transforms=...)`), so the coefficients are read in their own basis
on any machine. A read (the `read` stage, the parent fit a child's search starts from) then compares what
needs no sum over the rows: the day, its epochs, row count, rows dropped and settings; the coefficient
names, `n_own`, the term columns, the penalty blocks (name, term, columns, held, log penalty) and the curves'
columns exactly; the shared terms' bases exactly and their standardizations by the rule of the rate and content
fits (`stored_design.standardization_equal`; no model of this series has a standardized covariate today, its
slopes being 0/1 columns, so the record is empty).
`io.load_checked_day_fit`, what the `checks` stage, the held-out stage's held fits and the verify step read
with, also compares the pieces left out, the support, the kernels' counts and the terms left out exactly and
the column sums: each shared column's sum over the day's rows (every cell's fit shares them; the 0/1 columns,
the epochs' baselines and the wells' levels, exactly; the others within `1e-9` times the column's sum of
absolute values; a column all zero exactly) and each cell's own-history columns' sums over the rows of its
fit, the day's rows less its silent epochs (`io.own_column_sums`, in the same rule). A refusal names the fit
and the first value that differs, and says to read the fit with the code of its commit or to fit it again.

How to verify a run. After the fit (and held-out) stages, the shared verify step runs the full check on every
stored fit of a run, `fits/` and `heldout/*/full_fits/`, each with its day's stored cohort, and records per
fit that it passed in `<run>/verified_fits.json` (`series_runner.verify_fits`, through the family's
`load_checked_fit` and `read_cohort`):

```bash
python scripts/replay_models/verify_series_fits.py --run-dir <run folder>
```

**A design built with stored transforms.** Three transforms of this package decide the basis a day design's coefficients
are in, and each is computed by a complete QR or an eigen-decomposition, which give one basis of a space
among many: the kernels' constraint (`models.kernel_basis`), each clock curve's rotation into the
eigenbasis of its penalty (`models.penalty_eigenbasis`, `DayDesign.rotations`) and the own history's
constraint (`models.own_basis`). `design.design_transforms(design)` returns them as a
`design.DayTransforms` (a curve's rotation with its penalty's eigenvalues, read from its blocks; the
design records the kernel and own constraints it was built with, `DayDesign.kernel_constraint` and
`own_constraint`), and `build_day_design(model, prepared, transforms=...)` takes them in place of
computing them, after checking that the design has each one's piece and that each belongs to it (its
shape; orthonormal columns; a kernel zero at its ends and an own history zero at its largest lag; a
rotation or own constraint that makes its penalty the stored eigenvalues' diagonal, the null space
first, within `models.STORED_TRANSFORM_ATOL`), so a design built
again is in the basis of the stored coefficients
([the stored-fits design](design/2026-12-06-stored-fits-without-pickles.md)). Each cell's own columns
are then `PreparedDay.own_history(design.own_constraint)`'s, which the fit, the checks, the held-out
comparison and the mgcv comparison call (the computed constraint, or a design made before the
constraint was recorded, gives the day's own history itself, so a fit without `transforms` is unchanged). Without `transforms` the design is built
as before. A fourth is the shared fitter's: the sum-to-zero constraint of each clock curve (from the
day's rows), with which a curve's rotation fixes the basis (the columns are `B Z V`). It is carried as
`DayTransforms.base`, the pooled design's `basis_record()` as it is, and given to
`regression.design.build_design` as its `stored_basis`, which takes each constraint and refuses a
missing or unknown one. The fits of the draft run `draft1` were stored before the kernel and own constraints
were recorded, and its cohorts and fits are pickles, which this code refuses: the rebuild's run
(`rebuild-20261213`) replaced the draft runs as the pinned run.

## The run the figures read

One run folder under `<data root>/replay_content/models_mpfc_series/` (`paths.mpfc_series_root()`) is
pinned in `pinned_runs.py`, as the run and as its held-out stage: the run of the rebuild,
`rebuild-20261213`, on the real spikes, no longer a draft (the lead, 2026-12-14): a value read from it is
pending only for its own reason (a stale table or run record, a unit without a value). It was made in a folder outside the data root
(`/cumulus/edeno/mpfc_series_runs/`) and copied here unchanged on 2026-12-14, so the pieces' records
(`pieces/`) name the folder it was made in; the figure and the summary read the copy's tables by their
place in the run folder.

| Pinned as | Folder | Holds | Read by |
| --- | --- | --- | --- |
| `pinned_runs.MPFC_SERIES_RUN` (`paths.mpfc_series_run_dir()`) | `rebuild-20261213__response-real` | the cohort files, the fits, the readings, the summaries and the checks | Figure 7 (`scripts/figures/generate_figure07.py --run-dir`) and the mPFC summary (`reported/mpfc/series.py`, the `series_*` values of `paper/reported/mpfc.json`) |
| `pinned_runs.MPFC_SERIES_HELDOUT` (`paths.series_heldout_dir("mpfc")`) | `rebuild-20261213__response-real/heldout/folds5_block5_reml_models8e04ccca` | the held-out scores and their summary: 5 folds of blocks of 5 visits, the penalties chosen by REML in each fold | Figure 7 f and h (`--heldout-dir`) and the summary's `series_heldout_*` values: the gains of f and h, the place models' gains (`comparison.HELDOUT_PLACE_ENTRIES`: `series_heldout_place`, Q-place against Q-kinds; `series_heldout_place_beyond_relation`, Q-place-content against Q-content; and `series_heldout_relation_beyond_place`, Q-place-content against Q-place, which the stage did not make and the summary makes from the stage's stored scores, `comparison.COMPARISONS_FROM_SCORES`), and each gain over the held-out rows inside the event window and outside it (`..._event_window`, `..._outside_event_window`); the place models' and the regions' values are in no figure |

Both are read through one reader, `analysis/replay_models/mpfc/run_reader.py`: `pinned_folders` gives the two
folders, `read_run` the tables each caller asks for by name, refusing a missing file (every one named), a table
not read whole over the planned animals, and (for the summary) a held-out stage made on other fits;
`RunReading.record` and `files` say what was read.

What the stored plan records (`run.json`): the response `real`; every recording day with sorted mPFC
units, 11 days of the five animals, 74 analyzed epochs (chimi 4, j16 27, peanut 7, senor 13, wilbur 23;
four more epochs of those days are not analyzed by the epoch register, one `FIRST_EXPOSURE` and three
`SUSTAINED_NOISE`); all 31 models; every unit of each day; seed 0 and 2,000 draws; each unit's own
smoothness (`--choice per_response`) by the interleaved search without the exact finish. Those are the
plan command's defaults. The run was made at commit `a152b829` from a clean tree; the plan also records
the hashes of the four input tables (the event, event-arm, stop and q-value tables), the session-cache
entries it read and the analysis rules (`rules`).

The commands, from the repository root with the data root set (the scripts and the launcher are the ones of
"How to run"; the stages ran on two machines with A100 cards, one worker on each card, whose cards and
worker counts change nothing in the result; each stage's launches are recorded in the run folder,
`launch/*.sh`):

```bash
M=scripts/replay_models/mpfc
L=scripts/replay_models/launch_series.py
O=/cumulus/edeno/mpfc_series_runs

python $M/fit_mpfc_series.py plan --run-id rebuild-20261213 --response real --allow-real-response \
    --output-root $O
R=$O/rebuild-20261213__response-real
# the stages in this order, on each machine's free cards (<cards>) and cores (launch/*.sh records each launch)
python $L --run-dir $R --stages cohort <workers> --allow-real-response --go
python $L --run-dir $R --stages plain fit read --gpus <cards> --workers-per-gpu 1 --mem-fraction 0.9 \
    --allow-real-response --go
python $L --run-dir $R --stages summarize checks checks_summary <workers> --allow-real-response --go
python $L --run-dir $R --stages heldout --gpus <cards> --workers-per-gpu 1 --mem-fraction 0.9 \
    --allow-real-response --go
python $M/assess_mpfc_series.py heldout_summary --run-dir $R --allow-real-response
# then copied unchanged under the data root:
rsync -a $R/ Processed-Data/replay_content/models_mpfc_series/rebuild-20261213__response-real/
```

The launcher passes `--allow-real-response` on to each stage's workers, and runs the fit stage with its
default `--collinearity measure`. The held-out stage ran with the shared default settings and cold starts
(no `--fold-starts`), which give the settings folder's name. A run made today is not the pinned run (its
folder records another commit): to draw Figure 7 and build the summary from a new run, pin its folders in
`pinned_runs.py`.

## Figure 7

`scripts/figures/generate_figure07.py` draws Figure 7 from a run's stored tables (by default
the pinned run, `rebuild-20261213__response-real`, whose values the text cites, `reported/mpfc/series.py`) into `paper/figures/figure07/`; the
gallery of candidate example units and the examples table are written only when `--gallery-dir` names a
folder for them (an aid for choosing the examples, not committed). It reads the summaries and the held-out
summary through the mPFC run reader (`analysis/replay_models/mpfc/run_reader.py`, `read_run`), as the mPFC
summary does: the held-out summary optional (placeholders without one) and the held-out stage's run not
compared with the run's fits, where the summary requires both; what was read is the provenance's `read`. It replaced
the older mPFC figure on 2026-12-03 (its analysis was removed on 2026-12-05,
[history/2026-module-moves.md](history/2026-module-moves.md)). Nothing is fitted, and the script is a driver: it names
the summary tables it reads (`SUMMARY_TABLES`), calls the package (`read_inputs`) and lays the figure out
(`generate_figure`: the grid, sizes, letters, legend and checks). The reading is `run_reader.read_run` (the
summaries and the held-out summary) and, in `day_reader` (apart, so that the summary builder's reading imports no fit),
`read_days` (each day's cohort file, one day at a time, and the checks'
`cells` of `Q-kinds` and `joint`, in the checks folder `family.checks_dir` names: each kind's events, each unit's
events and rate, `DaysReading`) and `read_examples` (the days of the units drawn and their checks' `residuals`, each
unit's example made by `event_rasters.make_example`); each returns the files it read, which are the provenance's
`inputs` in the order read. The choice of the units drawn is `example_cells.select_examples` (the three rules'
tables `example_table`, `ripple_table`, `strong_table`, their candidates, the six columns and the seventh, in an
`ExampleSelection` that also writes its part of the provenance's details); the response calls are
`io.responding_cells_of`, as the summary's `responding_cells`. Every panel is drawn by a function of `visualization/mpfc_series_panels.py`
(`draw_example` for each column of a, `draw_images`, `draw_similarity`, `draw_population_panel`, `draw_shares`,
`draw_heldout` and `draw_dependence` for b to h; `example_axes` for a's columns, `draw_legend` for the kinds' legend), which reads no file. The gallery of candidates (`--gallery-dir`) is drawn by `visualization/mpfc_example_gallery.py` and its table of the candidates, each marked whether the figure draws it, is `example_cells.mark_in_figure`. Panels (the script's docstring has the details):

| Panel | What it reads |
| --- | --- |
| a, example units (no titles; the identities in the examples table) | per unit: the raster from the cohort file's 2 ms counts on the rows of the unit's fit (`event_rasters.event_raster`: the rows an event reaches are `kernel_pairs`', a lag with no row is drawn as no data); the observed rate as a histogram of 20 ms bins (two of the `Q-kinds` checks' 10 ms lag cells joined, `joined_lag_rates`; a row is in the lag cell of its nearest event of the set) under the model's smooth rate (`fitted_lag_rate`: a baseline times the kernel's rate change, the baseline reproducing the checks' expected spikes over the lag cells, the own history and the other terms averaged into it); the `Q-kinds` kernels and simultaneous bands from `kernel_curves`, as the firing rate relative to baseline (ticks 0.5×, 1×, 2×) |
| b | `kernel_curves` (`Q-kinds`), every unit, both kinds in the order of the SWR peak (`example_cells.image_order`) |
| c | `peak_times` (`Q-kinds`) and the calls of `responding_cells` on `kernel_curves`; per day `kind_similarity_by_day`, to the animals by `values_over_animals` and `spread_of_days` |
| d (its own row) | `kernel_curves__over_animals` (`cell_sd`, `cell_sd_noise_floor`, `cell_mean`) and `__spread_over_days`; the responding units' peak times (`peak_times`, units whose band excludes zero) in 20 ms bins, per day, an animal's the mean of its days' shares, averaged over the animals, with each animal's median (the mean of its days' medians; `summaries.peak_time_histogram`) |
| e (with f, the fourth row) | `responding_share__over_animals` and `__spread_over_days` (`Q-kinds`, `Q-lfp-only`): each kind, their difference, the SWRs without a non-local event |
| f | the held-out summary of the cross-validation run (`--heldout-dir`, by default the pinned settings folder `rebuild-20261213__response-real/heldout/folds5_block5_reml_models8e04ccca`): `gain_summary` and its animals for the comparisons of `HELDOUT_KIND_ENTRIES`, a row each, in nats per held-out spike: non-local events against no events (Q-event, B6), against all SWRs (Q-event, Q-lfp), all SWRs with the No SWR events against all SWRs (Q-control, Q-lfp), two kernels against one (Q-kinds, Q-event), then the SWRs without a non-local event (Q-lfp-only, Q-kinds); a dot per animal (its pooled gain, `animal_gains`) and the mean over the animals with the plain t interval over them (`heldout_gain_panels.draw_animal_gain`, on its side), on a linear axis (-0.001 to 0.0035, chosen from the pinned run so that every dot and interval is inside it; h shares it); a labeled placeholder when the run has no summary |
| g (with h, the fifth row: the content and reward effects on their own; the lead, 2026-12-04) | `responding_share__over_animals` and `__spread_over_days` of `joint`'s weighted kernels on the current arm's content and on reward, per kind (`DEPENDENCE_PAIRS`) |
| h | the held-out summary as f, for `HELDOUT_DEPENDENCE_ENTRIES`: the content on the current arm (Q-content) and reward on this visit (Q-reward), each against Q-kinds; drawn as f, on f's x axis, so that the two panels' gains read on one scale |

Panel a's six example units (`example_cells.strong_examples`, `strong_groups`, `strong_columns`; the lead, 2026-12-03 16:40):
eligible with a kept `Q-kinds` fit, a mean rate of at least 2 Hz over the rows of its fit and at least 200
events of each kind reaching them; a kernel's strength is its largest |log rate change| over the simultaneous
band's half-width where the band excludes zero, a unit's the smaller of its two kinds'; three units that
increase for both kinds and three that decrease for both, the strongest, at most two from one animal, the
animals with the fewest columns first, chosen among the group's ten strongest units (the gallery's; the cut is
widened only when they cannot fill the three columns). The units, their rate, events and strength are in the provenance
(`figure_units`) and, with `--gallery-dir`, in `figure07_draft_examples.csv`; the gallery shows the ten strongest of each group and the earlier patterns'
candidates.

The ripple-only examples (`example_cells.ripple_candidates`, model `joint`, which has the three kernels and
their checks; at least 2 Hz and at least 150 SWRs without a non-local event reaching the unit's rows): "non-local only" (responds
to SWR and No SWR events with one sign, no response to the SWRs without a non-local event) and "ripple-only
too"; the figure shows the top "non-local only" unit as panel a's seventh column, the gallery five of each.
The figure is checked by `publication_style.check_full_width` (the journal's limits of `check_journal_limits` and the full width, from one measurement) and is refused when it fails. With the
fifth row (2026-12-04) it was over the journal's height (22.2 cm against 20 cm); since 2026-12-05 it is saved
about 19.8 cm tall: the rows are shorter (no panel moved or left out), panel b's color bar carries its label
along the bar, the held-out panels' titles are one line, and the group labels of panels e and g are wrapped
in fewer lines.

## Not built yet

The validation runs.
