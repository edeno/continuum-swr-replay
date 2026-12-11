# The content series

The models of what an event represents: which arms of the track an event's content is on, and how that
follows behavior. They are built in the rate series' form ([rate_series.md](rate_series.md)): a base built in
steps, one model for each question, and one model with every term. `content.models.MODELS` is the table
the code runs. The validation on simulated outcomes came first (decision C5 of the series' plan); the real fits read
so far are drafts, and no value from them is a reported number.

## The form

- One row for each event and each of the nine arms. The outcome is the event's share of content on the arm;
  the nine shares of an event sum to 1.
- A multinomial logit within the event (the grouped softmax, one event per group, one draw per event): no
  event weight, no dispersion, no clustering by visit. So a unit's standard errors and bands are not
  calibrated by construction: events whose content is on one arm and events whose content is spread err in
  opposite directions, and the events of one visit are treated as independent. The validation measures their
  coverage; the intervals over the animals rest on the spread between the animals.
- A session's reference arm for its arm levels is the arm with the most content in it, so an arm without
  content in a session loses only its own rows (the events become eight-arm events); the fitted shares do not
  depend on which arm is the reference.
  An arm level is therefore relative to that session's own reference: raw arm levels are not comparable
  between sessions or between the kinds, and nothing reads them. Which arms content favors in a session (the
  first base step's question) is read from the fitted shares. The invariance holds because the arm levels are
  not penalized; a penalty on them would need levels coded around their mean.
- A term that is the same on an event's nine rows cancels, so an event-level covariate (reward on this visit,
  the clocks, the visit number, the two counters) enters only as a product with an arm indicator; the series
  refuses a column that is constant within every event.
- SWR and No SWR events are fitted separately, per animal; the kinds are compared by the difference of their
  fits. A fit by recording day is available (`--fit-by animal day`) but not run by default (the lead's
  decision, 2026-12-11); days are to be shrunk toward their animal once the models are settled. Each session
  has its own arm levels (the baseline, not penalized). In an animal's fit the role levels are fitted per day
  and read as the plain mean of the day copies (decision R1); a day copy without support drops that role's
  rows on that day (the events become eight-arm events; for a dropped current-arm copy they also leave the
  terms that act on the current arm), and is counted.
- The value and the uncertainty of an arm's well are slopes within the event's leaf arms: each leaf row is
  centered on its event's leaf mean, and the trunk rows carry none.
- Reward on this visit enters as `rew:cur` and as a curve over the time since arrival on the same rows
  (`s(t_arr, by = rew:cur)`, the rate series' step B3; decision C7), centered on those rows, so that `rew:cur`
  is the mean reward effect. As in the rate series, the number for the text is the effect averaged over the
  times at which the unit's events start (`rew_at_event_times`), the curve is shown, and no claim rests on the
  level alone: in the validation the level read 0.04 to 0.09 too high with nothing planted.
- An event later than 60 s after its visit's first poke-in is not analyzed (the cap on the time since
  arrival, the lead's decision of 2026-12-06; the rule, its reason and the dated diagnostics are in
  [rate_series.md](rate_series.md), "The form"). The content rows take it from the rate design: the
  events after the cap are among the starts the rate design does not count
  (`visit_cohort.not_at_risk_starts`, reason `after_visit_time_cap`), left out by
  `content_cohort.leave_out_not_at_risk` after the previous event's columns are made, so an event after
  the cap is still the previous event of the events after it. `t_leave` is read from the true final
  poke-out. The arrival curve's basis covers 0 to 60 s (51 basis functions, `series_form.CLOCK_BASES`),
  and the run's settings carry the cap and the range (`visit_time_cap_s`, `arrival_range_s`; the
  sensitivity checks: a cap and a range of 20 s, and no cap with a range of 20 s). The reference event
  length `L0` is still the median over the selected events before the leave-out, the events after the
  cap among them.
- One alternative full model, `joint:prev` (decision C8), adds the share that the previous event of the same
  kind, and of the other kind, in the same well visit put on the arm (lagged outcomes: in a simulated run they
  are made from the drawn shares). It is not in the base or in `joint`; the summarize stage puts every reading
  of `joint` beside the same reading of `joint:prev`.
- An event's end is its last sample, the event table's `event_end_s` (`content_cohort.EVENT_END`), and its
  duration the number of its samples times the sample interval, the table's `event_duration_s`
  (`content_cohort.EVENT_DURATION`, which `len` and the plain shares' length read). The time since the previous
  event (`prev_self_lag_s`, `prev_other_lag_s`: recorded, not modeled; `joint:prev` reads only whether a
  previous event exists; the cells of `successive_overlap` read it) runs
  from the previous event's last sample to this event's first sample, the rate series' lag from an event's end
  (`lag_from_end_s`). Until 2026-12-06 the rows' end was the start plus the duration, one sample (2 ms) after
  the last sample, so these times were 2 ms shorter than the rate series' for the same pair; the pinned run's
  rows were made that way.
- The plain shares' length cells (`plain_shares.observed_shares` on `length`) are left-closed, and a length
  within `visit_design.TIME_TOLERANCE_S` below a cell's lower edge is in the cell that starts there: lengths
  are whole samples made on epoch seconds, so a length on an edge (a multiple of 12.5 samples) can fall a float
  step below it. The clocks' cells take no tolerance.
- The recency curve acts on the visited other leaf arms only (decision C11): `s(log(since_visit), by = visited:oth)`.
  An arm never visited in the session has no recency (the covariate holds a stand-in there, which no model
  reads); its level is the familiarity curve's.
- Uncertainty is not in `joint` (the lead, 2026-12-03, decision C14; the rate series' D53): in the behavior model an
  arm's uncertainty is exactly value (1 - value) / (n + 1), with n the belief's evidence count; value is in the
  model and n is mostly recency (on the visited other arms the recency cells explain about 0.8 of the uncertainty
  within a session and recency with value about 0.87; diagnostic counts on the fourth draft's rows).
  `Q-uncertainty` stays as a question model read alone (`content.models.SUPPLEMENTAL`). Four variants of `joint`
  (`content.models.VARIANTS`, built by `series_form.variant`), each compared with `joint` on held-out data
  (`series_comparison.variant_comparisons`): `joint:unc` adds the uncertainty slope on every leaf row (the joint
  model as it was until 2026-12-03); `joint:value-smooth` has `s(value_arm)` in place of the value slope (on
  `value_arm_within_event`, so that the straight line is the curve's limit and the gain is read as nested);
  `joint:evidence` adds a slope on the standardized log(n + 1) of the visited other leaf arms
  (`visit_covariates.evidence_count`); the two last are experiments.
- The variant `joint:unc-visited` is the test of uncertainty beyond recency: every term of
  `joint`, and the uncertainty slope acting on the visited other leaf arms only (`uncert_visited_arm`: the
  deviation within the event over those rows, standardized over them). With the flexible recency curve and the
  familiarity curve in the model, that slope is the part of the uncertainty that the trials since the last visit
  and the visits' count do not give, so no residual covariate is built. In the behavioral model an arm's
  uncertainty is nearly a function of the trials since its last visit (the belief forgets by a fixed factor per
  trial), so the two may not be separable in this task: the power check
  (10 simulated data sets per scenario,
  made with the model table of 2026-12-02) found the planted slope in every data set and no gain with nothing or
  only recency planted.
- The content models analyze the events the rate models count (decision C9): an event that starts with no
  at-risk time before it is left out through the rate design's own list and counted per session and kind
  (`events_not_at_risk_left_out`); it stays available as a previous event.
- The base's last step is the familiarity curve (decision C6): a curve over "visits back" on whether that
  earlier visit to the arm exists, on the other leaf arms only. The reward-history curve then compares
  rewarded with unrewarded visits among visits that happened; an arm never visited has no earlier visit at
  any lag.
- Every model except C0 and the variants of `joint` (`joint:prev`, `joint:unc`, `joint:unc-visited`,
  `joint:value-smooth`, `joint:evidence`) is fitted a second time with the event's length (`:len`: the log duration less the median over
  the cohort's events of both kinds) on each role level and slope; a reading of that variant is at the median
  duration.
- Why the response is each event's share and not a count of time bins. The decoder gives a non-local event
  many time bins, and the bins of one event are not independent: most events stay on one arm from start to end,
  so the bins are one trajectory, not separate draws. A count response would read every bin as a separate draw:
  it would make the standard errors far too small and the model comparisons far too sure, and it would weight
  each event by its length. Since SWR events last longer than no-SWR events, it would also give the SWR events
  more weight in every term, which confounds the very comparison the series makes. With the share, each event
  is one observation of unit mass and counts once, whatever its length. (The retired content ladders measured
  this on real sessions; `docs/history/2026-12-retired-model-families.md`.)
- Why there is no term for the arm of the last rewarded well. At the events the series analyzes, the arm of the
  last rewarded well is nearly always the current arm (the animal is at the well it was just rewarded at, or
  the last reward was there), so an indicator of it is close to a copy of the current-arm role and its
  coefficient is not identified beside the current arm. Where the two differ, the events are too few and the
  term separates in many sessions. The retired ladders tried it in both forms and dropped it. The series
  carries reward on an arm through the arm's reward history (`Q-history`) and reward on this visit through
  `rew:cur`.
- Which estimand each variant gives. An event's length is measured after the event's kind is set (SWR events
  last longer), so it may lie on the path from the kind to the content (a longer event can travel farther from
  the current arm). The plain model gives the total effect of a term or of the kind, whatever runs through the
  length; its `:len` variant, read at the median length, gives the direct effect at a fixed length. Neither
  replaces the other: both are reported, each named for its estimand, and their difference is the part that
  runs through the length, not a sign that one fit is wrong.

## The code

| Part | Where |
| --- | --- |
| The columns, the term keys and the table of models | `analysis/replay_models/content/models.py` |
| The rows, the unit step, the design and the counts along the curves' axes | `analysis/replay_models/content/design.py` |
| The fit | `analysis/replay_models/content/fit.py` |
| The read stage's tables of one fit | `analysis/replay_models/content/readings.py` |
| Readings (levels, slopes, curves with simultaneous bands; over animals; spread over days) | `analysis/replay_models/content/summaries.py` |
| What the rate and content families share | `analysis/replay_models/series_form.py`, `series_readings.py`, `observed_cells.py` (the observed cells of the visit clocks), `visit_covariates.py` |
| The noise of the shares, calibrated to the real events by kind and length | `analysis/replay_models/content/noise.py` |
| The simulated response and its scenarios, with a truth for every reading | `analysis/replay_models/content/simulation.py` |
| Goodness of fit | `analysis/replay_models/content/checks.py` |
| Observed shares by class of arm over a visit's two clocks, with nothing fitted | `analysis/replay_models/content/plain_shares.py` |
| The run stages (plan, cohort, fit, read, summarize; checks, checks_summary) | `scripts/replay_models/content/fit_content_series.py`, `read_content_series.py`, `assess_content_series.py`, with the series' runner's run folder, plan, pieces, claims and launcher (`analysis/replay_models/series_runner.py` and `runs/series_pieces.py`: a plan names its family; the content family and its own stages are in `analysis/replay_models/content/family.py`) |
| The timing check of the columns read about each candidate arm | `content_cohort.CANDIDATE_ARM_COLUMNS`, checked in `content_cohort.content_rows` ([rate_series.md](rate_series.md), "Covariate timing") |
| The launcher of a run's stages (tmux, many workers) | `scripts/replay_models/launch_series.py` ([rate_series.md](rate_series.md), "How to run") |

The `read` stage also stores, for the model with every term at the animal unit, the model's fitted shares
(`fitted_shares`, `fitted_shares_by_second`, `fitted_recency_shares`: `content.readings.fitted_share_tables`): the tables of the
observed shares below, made by the same function (`plain_shares.observed_shares` with `share` the row's
predicted share, `content.checks.fitted_rows`) on the events of the fit's rows, for every class of arm,
so that Figure 5 and S5 draw the data and the model in the same cells (the lead, 2026-12-03).

The `rates` stage (`read_content_series.py rates`) stores, per animal and kind, what Figures 5 and 6 and S5 draw with nothing
fitted: the observed shares by class of arm over the two clocks and over the event's length
(`plain_shares.observed_shares`; over the time since arrival also in cells of 1 s, `observed_shares_by_second`,
for the comparison of rewarded and unrewarded visits), the share on a visited other well arm by the trials
since its last visit (`plain_shares.observed_recency_shares`), the share on the previous arm against the share
per arm on another well arm (`plain_shares.previous_arm_ratio`), the overlap of an event's content with the
previous event of its kind in the visit, less chance (`content.checks.successive_overlap`), and the
content-weighted rates (`content/content_weighted_rates`, on the rate
series' at-risk bins, `visit_cohort.cohort_rows` on the rate tables the plan records); `summarize` adds their
summaries over the animals. `pinned_runs.CONTENT_SERIES_RUN` names the run the figures read (`real-draft5`, a draft run). Its `rates` stage
stored every table the figures read, so no folder of side tables is needed: a figure's `--rates-dir` still
names another folder whose `summaries/` hold these tables, and by default it is the run's own.

The stages are the shared ones of the series' runner (`series_runner.fit_piece`, `read_piece`,
`summarize_piece`, `checks_piece`, `checks_summary_piece`); the content family's own `cohort` and `rates`
pieces are in `content/family.py`, and the content scripts parse the command and call them. The fitted rows are assembled in one function, `content.design.fitted_cohort` (the cohort
rows, each kind's rows, the previous event's columns, less the events the rate design does not count). A
stored fit carries the header of `analysis/replay_models/series_io.py` (the family and the digest of its models); a content fit stored
before the header (the drafts up to `real-draft4`) is refused by the reader and is read with the code that
made it.

The planned sessions are the epochs the register analyzes (read from the register, no database). The plan's
`source` lists the analyzed epochs with no row in the event-arm table (`analyzed_epochs_without_event_arm_rows`),
and each cohort piece lists, per kind, the sessions with no event of that kind (`sessions_without_events`); a
session without events is not an error.

The current arm against another well arm over the visit (`current_arm_clock_curves`, in the `read` stage for every model with a
clock curve; S5k and S5l draw it; the leaving curve's contrast at two times, `leaving_quarter_s_vs_2_s` in `values`, is in Figure 5c): the current role's level plus the current arm's curve over each clock (column `axis`), one
contrast with its covariance and the bands of every curve; for a time with no reward (`rew:cur` 0: the reward's addition is
`reward_effect_curves`), the other clock's curve, the drift and the other centered curves at their mean over the unit's
current-arm rows, the rule change where it does not apply, `len` 0; in an animal's fit the level is the mean of its kept day
copies, as `role_current`. Its mean over the unit's events is `role_current`: the role level is the current arm's level
averaged over the visit, not its value at a reference time. In the simulation its truth is the role level's plus the clock
curve's (on the length rows).

The clock readings (`clock_curves`, `current_arm_clock_curves`, `reward_effect_curves`) are read and banded only
inside the ranges the figures draw (`series_form.DRAWN_CLOCK_ENDS_S`: 0 to 8 s after arrival, 3 s to 0 before
leaving; the lead, 2026-12-10), by the rate series' one rule (`series_form.in_drawn_range`): a unit's
simultaneous band and the band over the animals take their critical value over the grid points inside the
range, and each table carries the range's end (`drawn_end_s`); past it the stored curve is kept and nothing
reads or draws it. The reason is a diagnostic of 2026-12-10 on the session cache (in no summary file): all 42
recording days have visits that reach 8 s after arrival, but only 33 have one at 15 s, 24 at 20 s, 21 at 30 s
and 10 at 60 s, so a reading past about 10 s averages days with no data there. Each point of a clock reading
over the animals carries the animals with an event row at or past it (`n_animals_reaching`) and, only in a run
with day fits, the days (`n_days_reaching`; [rate_series.md](rate_series.md), "The readings of every curve and
coefficient"). The
leaving contrast (`leaving_quarter_s_vs_2_s`, at 0.25 and 2 s) lies inside its range.

The observed shares (`plain_shares`) are per event and class of arm; each table also carries the share per arm of the class (`share_per_arm_<class>`: the class's share over the number of the event's arms in it, `arms_<class>`).
Figure 5 draws the share on the class (`share_<class>`; the arms of wells in the other patches together) against
the class's even share, its mean number of arms over nine (`plain_shares.mean_class_arms`: 1/9 for one arm, about
0.43 for the other patches' three or four well arms), and, in panel d, the six classes stacked to one
(`stacked_class_shares`: an event without a class counts 0 for it there). In the figure the cells nearest the
clock's zero are merged into one until that cell holds 5 % of the kind's events in the drawn range, summed over
the animals (`first_cell_ends`, `merge_first_cells`, `FIRST_CELL_SHARE`): few events start in the first second
after arrival. Nothing is left out: an animal's value in the merged cell is the mean over its events there, and
the cell is drawn flat over its span. The stored tables keep the cells below. An event has no `previous` class when it
has no previous well, and no `other_leaf_current_patch` class when the previous well is the current patch's
other well: its share there is missing, not zero, and it does not enter that class's mean. Each cell carries the
events with and without each class (`events_with_<class>`, `events_without_<class>`); a class's mean needs
`MIN_EVENTS` events that have the class (1: no threshold; a setting of the summary), and the summary over
animals is the mean over the animals that have a value, with their number (`n_animals_with_value`). The cells
are of equal width on linear axes (`series_form.observed_cells`: 0.5 s after arrival, 0.25 s before leaving;
5 trials since an arm's last visit; 25 ms of event length), and a line is drawn to the arrival and the leaving
point (the lead, 2026-12-02). Events whose clock has no value are in no cell and are counted (`events_without_clock`).

A run is a folder `models_content_series/<run id>__response-<real | simulated-<scenario>-<seed>>/`. A run of
the real response is refused without `--allow-real-response`; every stage of either family refuses a run
folder of the other family.

## The run the figures read

`pinned_runs.CONTENT_SERIES_RUN` names it: `real-draft5__response-real`, the folder
`<data root>/replay_content/models_content_series/real-draft5__response-real/` (`paths.content_series_run_dir()`), and its
one held-out stage is `heldout/folds5_block5_reml_models41d0fcb1/` in that folder (`pinned_runs.CONTENT_SERIES_HELDOUT`,
`paths.series_heldout_dir("content")`). These read it: Figures 5 and 6 (`generate_figure05.py`, `generate_figure06.py`),
Supplementary Figure S5 (`generate_supp_figure05.py`), and the behavior summary's content values
(`reported/behavior/content_series.py`, `reported/behavior/inputs.py`). It is a DRAFT run on the real shares, made before the
planned rebuild of the tables; every value read from it is marked pending.

The plan (`run.json`) records these settings, each but the units of the fit the `plan` command's default: all animals, kinds
`swr` and `no_swr`, all 34 models of the table, fits by `animal` and `day` (`--fit-by animal day`; the default until
2026-12-11, now `animal` alone), `--weak-prior-sd` 2.0, `--axis-constant-s` 0.1, `--seed` 0 and
`--n-draws` 2000. The plan command is not stored, so it is written from these settings and
`fit_content_series.py plan --help` (`plan` is its own subcommand; `--help` without it lists only `cohort` and `fit`). The
launcher is the one of every series (`launch_series.py` launches the family its plan names). The stages, devices, resume rules and the
examples with a simulated response are in [rate_series.md](rate_series.md), "How to run"; the examples there are simulated
runs, the commands below are those of the real run.

```bash
S=scripts/replay_models
python $S/content/fit_content_series.py plan --run-id real-draft5 --response real --allow-real-response \
    --fit-by animal day
R=$CSR_PROCESSED_DATA_DIR/replay_content/models_content_series/real-draft5__response-real
python $S/launch_series.py --run-dir $R --allow-real-response \
    --stages cohort fit read rates summarize checks checks_summary \
    --gpus <free cards> --workers-per-gpu 4 --cores-per-worker 2 --mem-fraction 0.5 --go
```

The launcher flags are those of the stored launch script (`<run>/launch/*.sh`): the stages in this order, `--allow-real-response`,
four workers on each card with two cores each, half of each card's memory; the recorded launch used six cards. The run's
`rates` stage stores the tables Figures 5 and 6 and S5 draw beside the fits. The held-out stage of the stored run scored the
animal fits only (50 of the 100 planned pieces; the day fits were not scored), with REML in each fold and 18 models (the
list is in the stage's `models.json`); the stored command was run from the stage script, not the launcher:

```bash
PIECES=$(for a in chimi j16 peanut senor wilbur; do for k in swr no_swr; do for f in 0 1 2 3 4; do
    echo ${a}__${k}__animal__fold${f}; done; done; done)
python $S/content/assess_content_series.py heldout --run-dir $R --allow-real-response --penalties reml \
    --models C0 C1 C2 C4 C5 joint 'joint without arms not visited recently' 'joint without Q-value' \
    'joint without Q-history' 'joint without the slow curves' joint:prev joint:len \
    'joint:prev without prev_other_arm' 'joint:prev without prev_self_arm' joint:unc joint:unc-visited \
    joint:value-smooth joint:evidence --piece $PIECES --device gpu --gpu <card> --mem-fraction 0.5
python $S/content/assess_content_series.py heldout_summary --run-dir $R --allow-real-response --allow-partial \
    --penalties reml --models <the same 18 models> --device cpu
```

The `PIECES` loop only spells the fold pieces' names (`<animal>__<kind>__animal__fold<k>`, as under `heldout/<settings>/`); the
stored record shows them on the command line of the worker script. `--allow-partial` is what the stored summary's provenance
records, because the day fits were not scored.

## The validation

Simulated outcomes on the real rows (`content.simulation`): the events, their durations and every
covariate are the real ones; only the shares are drawn. The noise reproduces, per kind and event-length
class, the share of events with all content on one arm, the share with three or more arms, and the sum of
squared shares (long SWR events are not fully reproduced: real ones split content more evenly over a few
arms); the role levels differ by day by the measured amount and depend on the event's length; No SWR events of
one visit share a visit-level deviation. Scenarios: `nothing`, `every_effect`, and one member of the
overlapping group planted alone (`familiarity_only`, `recency_only`, `patch_switch_only`, `history_only`,
`value_only`, `reward_curve_only`, `uncertainty_only`: the slope on the visited other leaf arms, no recency curve).
`every_effect` plants the terms of `joint` (so not the uncertainty).
Some scenarios have a variant without the planted length term (`nothing_no_length`, `every_effect_no_length`,
`recency_only_no_length`, `uncertainty_only_no_length`, `value_only_no_length`). One rule for the truths: a reading of a model without
the length terms, on a row where a length term is planted, has a known truth only when no length term is
planted (the role levels included); so the main, unadjusted models are validated on the `_no_length`
scenarios and the length-adjusted models on the others. The validation's measures are
estimate less truth, coverage of intervals and of whole curves, how often a term with nothing planted is
called an effect, and how often one member of the group is taken for another.

## The held-out comparison

The comparison of models on events they did not see (`assess_content_series.py heldout`, then
`heldout_summary`) uses the harness of the rate series: the folds, the loop over folds, the rule for a gain
and its reasons, and the summaries are `analysis/replay_models/series_comparison.py`, shared by both
families; `content/comparison.py` is the content series' part. Its module docstring is the
reference; in short:

- Folds: 5 folds of blocks of 5 visits within a session, over the visits that have an event of the kind; every
  event of a visit is in one fold.
- Fit: each compared model on the training events of the unit, the curve penalties chosen again by REML in
  each fold (the lead's decision C13, the default from the next draft; a fold's fit then takes nothing from
  the full-data fit; `--penalties held` holds them at the full fit's values, as the drafts up to `real-draft4`
  did). The fold fits do not compute the counts along
  the curves' axes, which only the readings use.
- Score: for a held-out event, the sum over its nine arms of the observed share times the log of the fitted
  share (the series' one-draw likelihood). The event's time since arrival is first clamped at the largest of
  its unit's training events in the fold, for every model alike (`series_comparison.clamp_arrival_to_training`;
  the scores count the events clamped and the largest clamp, `n_arrival_clamped` and `max_arrival_clamp_s`). An event that reads an arm level of its session or a role level of
  its day that the training fit left out is not scored, and is counted with the reason.
- Gain: the fuller model's score less the smaller model's, per held-out event scored by both; positive when
  the fuller model predicts held-out events better.
- Readings, as in the rate series: each base step; each question alone against its parent (the base; for the uncertainty, the drift model); each question with
  every other term in the model; value against reward history (the rival reading); and groups: the reward
  level and curve together, the slow curves, the alternative model `joint:prev` against `joint`, and the
  length terms `joint:len` against `joint`. The group "arms not visited recently" (decision C12, as changed by
  C14) is the recency curve and the patch switch together: `joint` against `joint` without the two
  (`NOT_VISITED_RECENTLY`). Each variant of `joint` is read against `joint`; `joint:unc-visited against joint` is
  the uncertainty beyond recency.
- A unit whose training fit in a fold the fitter refuses (`UnitFitRefused`: a numerical failure, a design
  that is not identified, a column with too little data, no row of a reference level, a failed penalty
  search) is not scored in that fold (reason "training fit failed", the fitter's message kept); the other
  units are fitted and scored, and the refused fits are counted by model and fold (`fold_fits_refused` in the
  stage's provenance). The summary refuses when every training fit of a model was refused in an animal, kind
  and unit (with `--allow-partial` it leaves that unit out whole and lists it, `units_left_out`). A full fit still stops on
  each refusal but one: a day whose fit ends at the Newton step limit is recorded without a value, with that
  status as the reason, and the animal's other days are fitted (`sessions.fit_units`, `record_step_limit`; the
  lead, 2026-12-11). With the penalties chosen again on the training rows (`penalties="reml"`) at the day, a model
  whose day fit was refused chooses its penalties without that day while its partner keeps it: those gains
  are not given (reason "penalties chosen on other rows"). The summary's counts of held-out and unscored
  events are over every session-fold, with or without a gain. In the real data this happens for per-day
  SWR fits on days with very few current-arm events on unrewarded visits (2 of 42 animal-days have fewer than
  5, 12 fewer than 10): there the reward level and the reward curve of a day rest on a handful of events (the
  lead, 2026-12-02: the support check stays as it is for now; a per-day reward reading is stated with this).
- As the rate series' check on simulated data showed, a question tested alone can show a small gain when it
  resembles a term that is really there; claims rest on the readings with every other term in the model and
  on the rival reading.

The entries drawn and reported are declared once (`content.comparison.HELDOUT_ENTRIES`): S5p draws
every entry, Figure 5f and Figure 6e those their text tests (`content.comparison.FIGURE5_HELDOUT_ENTRIES`,
`FIGURE6_HELDOUT_ENTRIES`; Figure 4i and 5e until the lead split the content figure in two, 2026-12-04), each read from the run's pinned held-out stage (`pinned_runs.CONTENT_SERIES_HELDOUT`, `paths.series_heldout_dir`; a run named on the command line: its one stage, `series_run_reader.only_heldout_dir`).
The behavior summary reports the animal fits' gains (`content_series_heldout_*`,
`reported/behavior/content_series.py`); a stage of a run by animal alone (the default) is complete without
day units. A stage of a run with day fits whose day units were not scored (the pinned draft) is read only when
every planned animal has a gain for every entry and kind, and its values are then pending with that reason.

## Goodness of fit

Each stored fit of the base model and of the model with every term is checked at each unit
(`assess_content_series.py checks`). The predicted shares are rebuilt from the fit and compared with the
observed shares; every standard error treats visits as the independent units and nothing else.

- Observed against predicted share by covariate cell (`in_model` marks the axes the model has a term for),
  and in cells of the predicted share (calibration). A cell with few visits has a standard error that is too
  small; each cell carries its counts. The calibration's `n_cells` counts the cells with a standardized
  value; those without one are counted apart (`n_cells_without_value`).
- Dispersion: the Pearson statistic per event against its expectation under one draw. Below 1: the shares
  are less variable than one draw (spread content). Above 1 can only come from a wrong mean.
- Successive events of a visit against pairs from different visits of the same session at the same well:
  positive when they repeat the same arms, negative when they avoid them.
- Residual correlation between arms within an event against what one draw implies, by the arms' relation
  on the track: positive between adjacent arms when content spreads along a path.
- The influence of each well visit on the fit (`visit_influence`, `replay_models/visit_influence.py`, shared
  with the rate series): the visit's leverage, its distance and, for each term, the change of the term in
  standard-error units when the visit's events are left out, from one Newton step at the stored fit with the
  penalties held ([design/regression_fitter.md](design/regression_fitter.md), "Influence"). One row per unit,
  visit and term, with the visit's rows, events and the time since arrival at its end. It is a screen:
  nothing is judged or left out by it.
