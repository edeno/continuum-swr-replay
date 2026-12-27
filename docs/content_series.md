# The content series

The models of what an event represents: which arms of the track an event's content is on, and how that
follows behavior. They are built in the rate series' form ([rate_series.md](rate_series.md)): a base built in
steps, one model for each question, and one model with every term, every term by the arm's place relative to
the animal (the lead's decisions of 2026-12-11, "The places"). `content.models.MODELS` is the table the code
runs. The validation on simulated outcomes came first (decision C5 of the series' plan); the real fits read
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
  the clocks, the visit number, the counters) enters only as a product with a place's indicator; the series
  refuses a column that is constant within every event.
- SWR and No SWR events are fitted separately, per animal; the kinds are compared by the difference of their
  fits. A fit by recording day is available (`--fit-by animal day`) but not run by default (the lead's
  decision, 2026-12-11); days are to be shrunk toward their animal once the models are settled. Each session
  has its own arm levels (the baseline, not penalized). In an animal's fit the place levels are fitted per day
  and read as the plain mean of the day copies (decision R1); a day copy without support drops that place's
  rows on that day (the events become events of fewer arms; for a dropped current-arm copy they also leave the
  terms that act on the current arm), and is counted.
- There are no length-adjusted models (the lead, 2026-12-11). The event's length (`len`) stays in the rows,
  which the mPFC series and the plain shares read, and the goodness-of-fit checks have a cell axis on it.
- An event later than 60 s after its visit's first poke-in is not analyzed (the cap on the time since
  arrival, the lead's decision of 2026-12-06; the rule, its reason and the dated diagnostics are in
  [rate_series.md](rate_series.md), "The form"). The content rows take it from the rate design: the
  events after the cap are among the starts the rate design does not count
  (`visit_cohort.not_at_risk_starts`, reason `after_visit_time_cap`), left out by
  `content_cohort.leave_out_not_at_risk` after the previous event's columns are made, so an event after
  the cap is still the previous event of the events after it. `t_leave` is read from the true final
  poke-out. The arrival curve's basis covers 0 to 60 s (51 basis functions, `series_form.CLOCK_BASES`),
  and the run's settings carry the cap and the range (`visit_time_cap_s`, `arrival_range_s`; the
  sensitivity checks: a cap and a range of 20 s, and no cap with a range of 20 s).
- The content models analyze the events the rate models count (decision C9): an event that starts with no
  at-risk time before it is left out through the rate design's own list and counted per session and kind
  (`events_not_at_risk_left_out`); it stays available as a previous event.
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
  the last reward was there), so an indicator of it is close to a copy of the current place and its
  coefficient is not identified beside it. Where the two differ, the events are too few and the
  term separates in many sessions. The retired ladders tried it in both forms and dropped it. The series
  carries reward on an arm through the arm's reward history (`Q-history`) and reward on this visit through
  `rew:<place>`.

## The places

Each arm of an event has a place relative to the animal (the lead's decisions of 2026-12-11;
`content_cohort.assign_places`, from the arm and the current well's arm):

| Place | The arms | In the model |
| --- | --- | --- |
| `current` | the current well's arm | a level, and every event-level term |
| `near_well` | the other well of the current patch | a level, and every event-level term |
| `near_trunk` | the current patch's trunk | a level, and every event-level term |
| `far_trunk` | the trunks of the two other patches | no level (its level is the arm effect, in `arm:session`); every event-level term |
| `far_well` | the four wells of the other patches | the reference |

The previous well is no longer a place of its own: it is the near well when the animal stays in its patch, and
a far well on the first visit after a patch switch (the patch just left, `left_patch`, has its own terms
there). The place is one penalized category (`place`, the weak penalty, `uncoded=("far_trunk",)`), so the
coded levels are those of `current`, `near_well` and `near_trunk`, each the log odds of the place's share
against a far well's for the unit's typical event (in a model with the recency curve, those of `current` and
`near_well` are with the terms about when each well was visited held equal, for a well visited before;
`place_<p>_typical`, below, has the visits as they were). Because `arm:session` gives each arm its own level, a
place's level compares an arm in that place with the same arm as a far well (a well arm) or a far trunk (a
trunk arm): `place_near_trunk` is the current patch's trunk against the same trunk when it belongs to another
patch, not against a well arm.

The levels by place of the event-level 0/1 variables are centered (the lead's decision 13 of 2026-12-11,
`content.models.CENTERED_LEVELS`): reward on this visit (`rew:<place>`), the level after a patch switch and
the level after a rule change (the level of each count curve by place), and the first visit after a switch
(`Q-first-visit`, `joint:first-visit`). On the rows of place `p` the column is `X` less the unit's mean of `X`
over its events, 0 on every other row, as the surprise's value is centered. So a place level is read at the
unit's mix of these variables, not at the rare corner where all are 0 (no reward, before the first switch,
before the first rule change). The coefficients keep their meaning (`X` 1 against 0) and are read per raw unit
on both scales. The unit step records each constant (`design.LEVEL_CENTERS` in the fit's `covariate_scale`),
and a held-out event reads the training fit's (`design.unit_centers`). The curves' `by` stay the 0/1 columns
(a curve acts only where `X` is 1 and sums to zero there), and the terms on the patch just left are not
centered (they act on far wells, not on a place level). The far trunks have no level, so their part of the
mix (the unit's mean times their level, on the far trunks' rows) goes to the trunk arms' effects and, with
the opposite sign, to the near trunk's level (a far trunk is a trunk that is not the near trunk): the near
trunk's level holds its own mix less the far trunks'. The design standardizes a centered column as it does
any column that is not 0/1, so its weak penalty is per SD of the centered column.

Every event-level term acts BY PLACE: one curve (or level) for each of the four places of
`content_cohort.EFFECT_PLACES` (`current`, `near_well`, `near_trunk`, `far_trunk`), against the far wells; each
term's key names its place (`content.models.by_place`). Of the terms about a well's own
past, the familiarity, the reward history and the evidence act on the far wells only, because the near well's
and the current well's own levels carry them; the recency acts on every visited well (below). The value and
the uncertainty are slopes within the event's leaf arms.

- Reward on this visit enters as `rew:<place>` (its column centered, above) and as a curve over the time
  since arrival on the rewarded rows of the place (`s(t_arr, by = rew:<place>)`, the rate series' step B3;
  decision C7), centered on those rows, so that `rew:<place>` is the mean reward effect. As in the rate series, the number for the text is the effect
  averaged over the times at which the unit's events start (`rew_at_event_times:<place>`), the curve is shown,
  and no claim rests on the level alone.
- The current well's own level (`current:well`): on the current arm's row, one level per well, effect coded
  (the six sum to zero: `content_cohort.CURRENT_WELL_COLUMNS` are -1, 0, 1 for wells 0 to 4, well 5 the
  negative of their sum), so that `place[current]` stays the mean over the wells.
- The surprise (`Q-surprise`, as the rate series' `rew:value`): `rew:value_cur:<place>`, `rew` times the
  current well's value less the unit's mean of it over its events, on the place's rows. The center is recorded
  in the fit's `covariate_scale` (`design.SURPRISE_CENTER`), and a held-out event reads the training fit's; a
  missing current value is the center (the neutral value, counted). So `rew:<place>` stays the reward effect
  at the unit's mean value. A slope with a support column (`Slope(..., support=<0/1 column>)`) is the rule for
  a column that is 0 on most rows.
- The relative value (`Q-relative-value`, `joint:relative-value`): `rel_value:<place>`, on the place's rows, the
  value of leaving less the value of staying for the animal's next choice (`design.relative_value`): the larger
  of the other two patches' mean values (each the mean of its two wells') less the near well's value, all
  beliefs before this visit's outcome, less the
  unit's mean of it over its events (`design.RELATIVE_VALUE_CENTER`; a held-out event reads the training fit's;
  an event with a missing value among the five other wells is at the center, counted). It is Comrie et al.'s Switch value less
  Stay value, seen from the well the animal is at; `relative_value_switch_minus_stay_preoutcome` of the trial table is
  that of the choice that brought the animal to this well, so it is not read (that of the next choice is nearly this one, updated by this visit's outcome). The value
  slope within the leaf arms (`value_arm`) cannot show an effect of the relative value, because much of the content on the paths to other patches is on the
  trunks, which carry no value. The beliefs about the unvisited patches move back toward 0.5 over some
  ten to twenty trials, so the relative value is nearly the near well's value with its sign turned: on the near
  well's rows the term cannot be told from a slope of that well's own value.
- The value and the uncertainty of an arm's well are slopes within the event's leaf arms: each leaf row is
  centered on its event's leaf mean, and the trunk rows carry none.
- The familiarity curve (`s(log(k), by = V_arm:far)`, `Q-familiarity`): a curve over "visits back" on whether
  that earlier visit to the arm exists, on the far wells. The reward-history curve (`Q-history`, with the
  familiarity curve) then compares rewarded with unrewarded visits among visits that happened; an arm never
  visited has no earlier visit at any lag.
- The recency curve acts on every visited well, whatever its place (the lead, 2026-12-27; on the visited far
  wells only before): `s(log(since_visit), by = visited)`, one curve. The current well's count is from its visit
  before the present one. While the animal stays in a patch the counts of its two wells hardly vary, so their
  levels hold them, but on the first visit after a patch switch both wells have gone unvisited for a while, and on
  the second the current well has (from the third on the model's counts are 2 and 3); with the curve on the far wells alone the terms of the
  switch took that effect. An arm never visited in the session has no recency (the covariate holds a stand-in there,
  which no model reads): a far well's level is then the familiarity curve's in a model with it, and the current and the near well
  have a term each, `never:<place>` (1 where the well was not visited before the present visit), in every model
  with the recency curve. So their place levels are those of a well visited before, at the curve's mean.
- After a patch switch: a curve over the visits since the switch on each place, and one on the leaf arms of
  the patch just left (`s(since_patch_switch, by = <place>)`, `left_patch`; the analog of Gillespie et al.
  2021's previous goal). With the recency curve they are one question, `Q-recency-and-switch`: on the patch
  just left the two are nearly the same covariate. `Q-first-visit` (supplemental, as the rate series')
  has an indicator of the first visit after a switch at each of those places instead.
- The drift (`s(trial, by = <place>)`) and the curves after the session's first real rule change
  (`s(since_rule_change, by = <place>)`, a level and a curve on the rows after the change) act by place.
- Uncertainty is not in `joint` (the lead, 2026-12-03, decision C14; the rate series' D53): in the behavior
  model an arm's uncertainty is exactly value (1 - value) / (n + 1), with n the belief's evidence count; value
  is in the model and n is mostly recency. `Q-uncertainty` stays as a question model read alone
  (`content.models.SUPPLEMENTAL`), its parent `Q-drift`.

## The table of models

`content.models.MODELS` (keys of `content.models.TERMS`; `<p>` stands for each of the four places of
`EFFECT_PLACES`, `<s>` for those and `left_patch`):

| Model | Parent | Adds |
| --- | --- | --- |
| C0 | | `arm:session` |
| C1 | C0 | `place` |
| C2 | C1 | `s(t_arr, by = <p>)` |
| C3 | C2 | `rew:<p>` |
| C4 | C3 | `s(t_arr, by = rew:<p>)` |
| C5 | C4 | `s(t_leave, by = <p>)` |
| C6 | C5 | `current:well` (the base) |
| Q-familiarity | C6 | `s(log(k), by = V_arm:far)` |
| Q-history | Q-familiarity | `s(log(k), by = R_arm:far)` |
| Q-value | C6 | `value_arm` |
| Q-surprise | Q-value | `rew:value_cur:<p>` |
| Q-relative-value (supplemental) | Q-value | `rel_value:<p>` |
| Q-recency-and-switch | C6 | `s(log(since_visit), by = visited)`, `never:current`, `never:near_well`, `s(since_patch_switch, by = <s>)` |
| Q-first-visit (supplemental) | C6 | `first_visit:<s>` |
| Q-drift | C6 | `s(trial, by = <p>)` |
| Q-uncertainty (supplemental) | Q-drift | `uncert_arm` |
| Q-rule-change | C6 | `s(since_rule_change, by = <p>)` |
| joint | | the base and every question's terms but the supplemental ones (42 terms) |

The variants of `joint` (`content.models.VARIANTS`, built by `series_form.variant`), each compared with `joint`
on held-out data (`series_comparison.variant_comparisons`):

- `joint:unc` adds the uncertainty slope on every leaf row (the joint model as it was until 2026-12-03);
- `joint:unc-visited`, the test of uncertainty beyond recency: the uncertainty slope on the visited far wells
  only (`uncert_visited_arm`: the deviation within the event over those rows, standardized over them). With the
  flexible recency curve and the familiarity curve in the model, that slope is the part of the uncertainty
  that the trials since the last visit and the visits' count do not give;
- `joint:value-smooth` has `s(value_arm)` in place of the value slope (on `value_arm_within_event`, so that
  the straight line is the curve's limit and the gain is read as nested);
- `joint:evidence` adds a slope on the standardized log(n + 1) of the visited far wells
  (`visit_covariates.evidence_count`);
- `joint:first-visit` has the first-visit indicators in place of the patch-switch curves, each in the switch
  curve's place in the table (not nested with `joint`: `content.models.NOT_NESTED`);
- `joint:before-switch` adds `s(until_patch_switch, by = next_patch)`, a curve over the visits until the next
  patch switch on the leaf arms of the patch the animal moves to next. It reads the later visits: it describes.
- `joint:relative-value` adds `rel_value:<p>`, the relative value of the next choice by place.

One alternative full model, `joint:prev` (decision C8), adds the share that the previous event of the same
kind, and of the other kind, in the same well visit put on the arm (lagged outcomes: in a simulated run they
are made from the drawn shares). It is not in the base or in `joint`; the summarize stage puts every reading
of `joint` beside the same reading of `joint:prev`.

Two reduced forms of `joint` (`content.models.REDUCED_FORMS`, not models of the run): `joint with leaving on
current and near_trunk only` and `joint with drift on far wells only` (one drift curve on the far wells in
place of the four by place). They are a check of the curves by place, not a selection: the held-out stage
reads `joint` against each.

## The readings

The estimand ids of `content.summaries.ESTIMANDS` (the `values` table, on both scales of `SCALES`) are the
contract with the figures and the reported values:

| Estimand id | What |
| --- | --- |
| `place_current`, `place_near_well`, `place_near_trunk` | each coded place's level against a far well (an animal's: the mean of its day copies); in a model with the recency curve the levels of the current patch's two wells are with the terms about when each well was visited held equal |
| `place_current_typical`, `place_near_well_typical` | the same two levels at a typical visit, in a model with the recency curve: the place's well visited as long ago as it was at the unit's events, against a far well visited as long ago and as often as the far wells were (`design.recency_mix`; the familiarity curve is not centered, so a level alone is against a far well with no earlier visit in it). The text and Figures 5c and 5d read these, and `place_clock_curves` is about them; the behavior summary has both |
| `share_<place>` (the five places) | the place's fitted share over the unit's events, read from the cohort rows (the delta method) |
| `rew:<p>` | the mean reward effect on the place |
| `rew_at_event_times:<p>` | the reward effect averaged over the times since arrival at which the unit's events start |
| `leaving_quarter_s_vs_2_s:<p>` | the leaving curve at 0.25 s against 2 s before leaving |
| `current_well:<well>` (wells 0 to 5) | the current well's own level (per raw unit) |
| `value_arm`, `surprise:<p>` | the value slope; the surprise per unit of the current well's value |
| `relative_value:<p>` | the relative value of the next choice, per unit (`Q-relative-value`, `joint:relative-value`) |
| `uncert_arm`, `uncert_visited_arm`, `evidence_visited_arm` | the variants' slopes |
| `after_patch_switch:<s>`, `first_visit:<s>`, `after_rule_change:<p>`, `before_patch_switch` | the levels after (before) a change |
| `never:current`, `never:near_well` | the level of the place when its well was not visited before the present visit |
| `prev_self_arm`, `prev_other_arm` | `joint:prev`'s coefficients |

The curve tables of the `read` stage (`content.readings.CURVE_TABLES`; every one carries a `place` column,
`series_readings.CURVE_LABEL_COLUMNS`): `clock_curves`, `place_clock_curves`, `reward_effect_curves`,
`drift_curves` (each by place); `lag_curves`, `familiarity_curves`, `recency_curves` (the
first two on the far wells; the last one curve for every visited well, its `place` only a label),
`value_curves`; `count_effect_curves_<count>` for the trials since the rule change, the visits since the
patch switch and the visits until it (each by place, the last on `next_patch`). `day_levels` holds each
day's copy of the place levels.

Each coded place against a far well over the visit (`place_clock_curves`, in the `read` stage for every model
with a clock curve; the leaving curve's contrast at two times is `leaving_quarter_s_vs_2_s:<p>` in `values`):
the place's level plus its curve over each clock (column `axis`), one contrast with its covariance and the bands
of every curve; with the centered levels at the unit's mix (the typical event; the reward's addition at a time
is `reward_effect_curves`), the other clock's curve, the drift and the other centered curves at their mean over
the unit's rows of the place; in an animal's fit the level is the mean of its kept day copies, as
`place_<p>`. Its mean over the unit's rows of the place is `place_<p>` (of the current patch's
wells, in a model with the recency curve, `place_<p>_typical`): the place level is the place's level
averaged over the visit, not its value at a reference time.

The clock readings (`clock_curves`, `place_clock_curves`, `reward_effect_curves`) are read and banded only
inside the ranges the figures draw (`series_form.DRAWN_CLOCK_ENDS_S`: 0 to 8 s after arrival, 3 s to 0 before
leaving; the lead, 2026-12-10), by the rate series' one rule (`series_form.in_drawn_range`): a unit's
simultaneous band and the band over the animals take their critical value over the grid points inside the
range, and each table carries the range's end (`drawn_end_s`); past it the stored curve is kept and nothing
reads or draws it. The reason is a diagnostic of 2026-12-10 on the session cache (in no summary file): all 42
recording days have visits that reach 8 s after arrival, but only 33 have one at 15 s, 24 at 20 s, 21 at 30 s
and 10 at 60 s, so a reading past about 10 s averages days with no data there. Each point of a clock reading
over the animals carries the animals with an event row at or past it (`n_animals_reaching`) and, only in a run
with day fits, the days (`n_days_reaching`; [rate_series.md](rate_series.md), "The readings of every curve and
coefficient"). The leaving contrast (at 0.25 and 2 s) lies inside its range.

The recency curve (`recency_curves`, Figure 5d: `joint`, every visited well, against the curve's mean over
the unit's rows of visited wells) is drawn from 0 to 20 visits since the arm's last visit (one count per well
visit, as the visits around a patch switch of Figure 5a and S5t: the figures label both in visits, the lead, 2026-12-13)
(`content.design.RECENCY_DRAWN_END`, which Figure 5d's axis and the behavior summary share). The model's
count is 2 on the well visited just before the present visit, and the current well's runs from its visit before
the present one (3 when the animal goes back and forth in its patch), so the figures (5d, S5n and
the strip of S5a) and the behavior summary draw and report it less 1, as the visits since the arm's last
visit (`content.design.visits_since_last_visit`; the lead, 2026-12-13; the model is unchanged): 1 is the well
visited just before the present visit, which is the near well but on the first visit after a patch switch (then
the well just left). Its stored band is over the whole grid (the model's count 2 to 200, 1 to
199 visits since). The behavior summary reads it with
`series_readings.curve_at` and `points_band_excludes` (`reported/behavior/content_series.py`,
`recency_values`; question 3.23, Figure 5d): at the grid's first point, 1 visit since, the odds ratio with its
pointwise 95 % interval, the animals on its side of 1 and the point, for SWR, No SWR and SWR over No SWR
(`content_series_recency_first_point_{swr,no_swr,difference}` with `_low`, `_high`, `_animals_same_sign`,
`_visits`); and for each kind the grid points within the drawn range
(`content_series_recency_band_points_{swr,no_swr}`) and those at which the simultaneous band excludes 1
(`content_series_recency_band_excludes_one_{swr,no_swr}`).

## The code

| Part | Where |
| --- | --- |
| The columns, the term keys and the table of models | `analysis/replay_models/content/models.py` |
| The rows, the unit step, the design and the counts along the curves' axes | `analysis/replay_models/content/design.py` |
| The fit | `analysis/replay_models/content/fit.py` |
| The read stage's tables of one fit | `analysis/replay_models/content/readings.py` |
| Readings (levels, slopes, curves with simultaneous bands; over animals; spread over days) | `analysis/replay_models/content/summaries.py` |
| What the rate and content families share | `analysis/replay_models/series_form.py`, `series_readings.py`, `observed_cells.py` (the observed cells of the visit clocks), `visit_covariates.py`, `content_rates.py` (the observed rate of content by place: the content series' observed shares times its events, over the rate series' at-risk seconds) |
| The noise of the shares, calibrated to the real events by kind and length | `analysis/replay_models/content/noise.py` |
| The simulated response and its scenarios, with a truth for every reading | `analysis/replay_models/content/simulation.py` |
| Goodness of fit | `analysis/replay_models/content/checks.py` |
| Observed shares by class of arm (the places) over a visit's two clocks, with nothing fitted | `analysis/replay_models/content/plain_shares.py` |
| The run stages (plan, cohort, fit, read, summarize; checks, checks_summary) | `scripts/replay_models/content/fit_content_series.py`, `read_content_series.py`, `assess_content_series.py`, with the series' runner's run folder, plan, pieces, claims and launcher (`analysis/replay_models/series_runner.py` and `runs/series_pieces.py`: a plan names its family; the content family and its own stages are in `analysis/replay_models/content/family.py`) |
| The timing check of the columns read about each candidate arm | `content_cohort.CANDIDATE_ARM_COLUMNS`, checked in `content_cohort.content_rows` ([rate_series.md](rate_series.md), "Covariate timing") |
| The launcher of a run's stages (tmux, many workers) | `scripts/replay_models/launch_series.py` ([rate_series.md](rate_series.md), "How to run") |
| The content maps (below): the common frame, the values and readings of each page, the reader of the stored values, the drawing | `analysis/replay_models/content/map_frame.py`, `map_values.py`, `map_readings.py`, `map_outputs.py`; `visualization/content_map_panels.py`; `scripts/replay_models/content/draw_content_maps.py` |

The `read` stage also stores, for the model with every term at the animal unit, the model's fitted shares
(`fitted_shares`, `fitted_shares_by_second`, `fitted_recency_shares`: `content.readings.fitted_share_tables`): the tables of the
observed shares below, made by the same function (`plain_shares.observed_shares` with `share` the row's
predicted share, `content.checks.fitted_rows`) on the events of the fit's rows, for every class of arm,
so that Figure 5 and S5 draw the data and the model in the same cells (the lead, 2026-12-03).

The `rates` stage (`read_content_series.py rates`) stores, per animal and kind, what Figures 5 and 6 and S5 draw with nothing
fitted: the observed shares by class of arm over the two clocks and over the event's length
(`plain_shares.observed_shares`; over the time since arrival also in cells of 1 s, `observed_shares_by_second`,
for the comparison of rewarded and unrewarded visits), the share on a visited well arm of another patch by the trials
since its last visit (`plain_shares.observed_recency_shares`: the rows the recency curve acts on,
`far_well_visited`, so the well just left is among them on the first visit after a patch switch and the
other well of the current patch is not; the lead, 2026-12-20), the overlap of an event's content with the
previous event of each kind in the visit (`past_kind`), less chance (`content.checks.successive_overlap`: the
previous event is the model's, the visit's most recent earlier event of that kind, whose share and lag the cohort
rows store as `prev_self_arm`, `prev_other_arm` and their lags, which can be an event the cohort leaves out as not
at risk; chance is the overlap's mean over the pairs of an event of the kind and an event of the past kind from
different visits of the session at the same well, per animal, cohort events only, so the two populations of
previous events differ by those few events; the piece reads the animal's cohort of the other kind too; until 2026-12-17 only the previous event of
the same kind, by start order, which pairs a few No SWR events otherwise than the model's rule), the shares by
class of arm by the visits until the next patch switch and since the last one
(`plain_shares.observed_count_shares`, `observed_count_shares`: an event is counted at its visit's count only
where the count applies, `series_form.curve_applies`, the rate series' rule, and the events where it does not are
counted in `events_count_not_applied`; Figure 5a and S5t, as Figure 4c for the rate; the lead, 2026-12-13), and the
content-weighted rates (`content/content_weighted_rates`, on the rate
series' at-risk bins, `visit_cohort.cohort_rows` on the rate tables the plan records), and how often a well of
another patch is replayed by the visits since its last visit (`content/well_replay_rates.py`,
`well_replay_rates` and `well_replay_slopes`: the events' summed share on its arm per at-risk second, against the
well's own rate in the session, and the change per doubling of the visits since; the quantity of Gillespie et al.
2021, there per trial; the lead, 2026-12-27); `summarize` adds their
summaries over the animals. `pinned_runs.CONTENT_SERIES_RUN` names the run the figures read ("The run the figures read", below). Its `rates` stage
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

The observed shares (`plain_shares`) are per event and class of arm; each table also carries the share per arm of the class (`share_per_arm_<class>`: the class's share over the number of the event's arms in it, `arms_<class>`).
The classes are the model's five places ("The places", above; `plain_shares.ARM_CLASSES` and `arm_classes` call
`content_cohort.assign_places`, the one rule of a place; the lead, 2026-12-13: the data and the model in one
vocabulary), so the observed and the fitted shares are read on the arms the model's levels compare. The previous
well is no class of its own here either (the rates stage stored its arm's share against another well arm,
`previous_arm_ratio`, for Figure S5e until the lead redrew S5e as the other well's arm of the patch,
2026-12-13; runs made before then still hold the table).
Figure 5 draws the share on the class (`share_<class>`; the four well arms of the other patches together) against
the class's even share, its mean number of arms over nine (`plain_shares.mean_class_arms`: 1/9 for one arm, 2/9
for the far trunks, 4/9 for the far wells); the stacked shares (`content_series_panels.draw_where`, Figure S5r
since 2026-12-18) draw the five classes stacked to one (`stacked_class_shares`: an event without a class
counts 0 for it there). In the figure the cells nearest the
clock's zero are merged into one until that cell holds 5 % of the kind's events in the drawn range, summed over
the animals (`first_cell_ends`, `merge_first_cells`, `FIRST_CELL_SHARE`): few events start in the first second
after arrival. Nothing is left out: an animal's value in the merged cell is the mean over its events there, and
the cell is drawn flat over its span. The stored tables keep the cells below. With its nine rows an event has
every class; a class with no row of the event (the rows of a fit that left out an arm) has a missing share, not
zero, and the event does not enter that class's mean. Each cell carries the
events with and without each class (`events_with_<class>`, `events_without_<class>`); a class's mean needs
`MIN_EVENTS` events that have the class (1: no threshold; a setting of the summary), and the summary over
animals is the mean over the animals that have a value, with their number (`n_animals_with_value`). The cells
are of equal width on linear axes (`series_form.observed_cells`: 0.5 s after arrival, 0.25 s before leaving;
5 trials since an arm's last visit; 25 ms of event length), and a line is drawn to the arrival and the leaving
point (the lead, 2026-12-02). Events whose clock has no value are in no cell and are counted (`events_without_clock`).

A run is a folder `models_content_series/<run id>__response-<real | simulated-<scenario>-<seed>>/`. A run of
the real response is refused without `--allow-real-response`; every stage of either family refuses a run
folder of the other family.

## The content maps

Working views for the lab, with nothing fitted, and the source of Figure 5 and S5s: where the content of the analyzed
events (`cohort_selection.select_analyzed_events`) lies on the track, drawn on a common frame of the
track: the page of all visits, then one page per comparison of Figure 5, in the order of its panels,
with the page across a patch switch after the first-visit page. Each page has the kinds in rows (No SWR,
SWR, and SWR minus No SWR in log2) and time (or the steps of the comparison) in columns. A map is log2
of the mean over the animals with an event of each animal's share of content time in a segment of an
arm, against an even spread over the drawn track (`map_values.against_even`); on the place pages,
against the same arm when it is in another patch (`against_same_arm`); a contrast's third column is the
difference of its first two. A cell that fewer than all animals reach names its count of animals
(`content_map_panels._count_text`). Every page leaves out the events of the visits before an epoch's
first patch switch (no patch just left); `events.parquet` and `content.npy` keep them, and the
manifest counts them. The pages of `map_values.BY_ANIMAL` are also drawn animal by animal.

- **The frame.** The current well's arm at the lower left, its sibling at the lower right, and the
  two other patches above: by history (`means_*`, which leads) the patch just left at the upper left
  (before the first switch, the patch next to the current well); in the strict frame (`strict_*`) a
  mirror image of the track, the patch next to the current well at the upper left whatever was left,
  with the pages about history drawn once for each side the animal came from
  (`map_frame.track_roles`, `arms_by_role`; the strict frame is made by `map_values.frame_view`).
- **The weightings.** Each event counts in its epoch's share and each epoch the same in its animal's
  (the default), or an animal's events pooled (`*_by_events`; `map_values.content_shares`).
- **The content.** Each event's content time on each arm (the content-mass run,
  `measure_content_mass_along_arms.py`) spread over 20 segments of the arm as the content along the
  arms spreads it (`content_along_arms`), drawn in 10 (the page of all visits and the clocks of a
  visit draw the 20); content on a junction bin is refused. An epoch's share is of its events' pooled
  content time.
- **The visits.** Read from the session cache (`prepared_port_experiences`); the track graph from the
  epoch's session cache entry and the head position from its decode frame
  (`visit_rule_inputs.read_epoch_position`). The visits since a well's last visit count from the
  visit before the current one (1: the visit just before; -1: not visited yet in the epoch), one less
  than the event-arm table's `visit_recency_trials`: the count the content series' recency curve is
  drawn on (`content.design.visits_since_last_visit`). The visits
  until the next patch switch are -1 in the epoch's last patch (no next switch), where
  `visit_covariates.visits_until_patch_switch` counts to the epoch's last visit.

`scripts/replay_models/content/draw_content_maps.py` writes to `<data root>/content_maps/` (or
`--output-dir`): each page as PNG and PDF, the combined PDFs, the events in the frame
(`events.parquet`, `content.npy`), the values drawn (`drawn_*.npz`, `by_animal_*.npz`: NumPy archives with one array per page and field,
`<page>.titles`, `<page>.log` and `<page>.mark` (each column's animal: its median position and the 2.5th and
97.5th percentiles of its positions over the column's events, `map_values.animal_mark`, `drawn_marks`; NaN
where a page draws none), or `<page>.by_animal` and `<page>.counts` with the animals' names in `animals`;
no pickle), the readings
animal by animal, unrounded, one row per reading and animal (`readings_per_animal.csv`,
`across_switch_per_animal.csv`), and their summaries over the animals with a finite value
(`readings_summary.csv`, `across_switch_summary.csv`; `map_readings.summarize_readings`). The readings
are the lab's working statements about the maps, not reported values. Last, a manifest with
`figure_utilities.figure_record`'s keys (the commit read before anything is computed, the inputs with
each epoch's decode frame), the event table's sha256 (`event_table`) and that of the content-mass run's
manifest (`content_mass_along_arms`), the record of the rules and the session-cache entries read, and every file
written with its sha256; every page is computed and its data checked before a file is written. A
content-mass run made from another event table is refused, as the figures refuse it; `--draft` draws
marked pages from it.

**Figure 5** draws blocks of these values, one in each of its panels (`generate_figure05.py`,
`content_map_panels.draw_map_block`, the columns in `content_map_panels.STRIP_BLOCKS` and, for panel d,
`RECENCY_BLOCK`; one strip above the panels, Figure 5a, until 2026-12-19): the frame by history with each epoch weighted the
same (`drawn_means.npz`), the time since arrival (its first and last columns), the time until leaving (its first and last) and, of the page across a patch
switch, the four columns after the move (the lead, 2026-12-18: the columns before it, where the upper left
patch is the one moved to next, are on the lab's pages only), each column read by its stored title, coarsened to five segments an arm (`map_values.coarser_log`:
the log2 of the mean of the joined segments' ratios, the map five segments would give), and the animal
as a dot at its median position. It reads them through `map_outputs.read_content_maps`, which refuses a
folder whose run did not finish (no manifest), a draft, one that does not hold the analyzed epochs, and a
stale one (`map_outputs.content_maps_staleness`: made from another event table or under other rules,
from other well visits, from another content-mass run or one made from another event table, or a values
file that is not the one written); the decode frames the head positions came from are recorded but not
hashed again. In the page across a switch (frame by history) the animal's patch keeps its place, so its
columns carry the animal's mark like the other pages (the strict frame keeps the dots at the wells).

**Figure S5s** draws the page of the visits since each other well was last visited (`recent_visits`, the
same file, `generate_supp_figure05.py`, `content_map_panels.RECENCY_BLOCK`), its five columns by their stored
titles, read through `map_outputs.read_content_maps` as Figure 5 reads its columns, as one strip with its key
(`draw_map_strip` given that block); Figure 5d draws the same block. On this page each leaf arm of another well is drawn over the events at
which that arm's own well was last visited the column's number of visits ago, so the arms of one map come
from different events; the trunk arms and the current well's arm have no such count and are gray, as is an
arm with no event. The page stores no animal mark; the dot is the frame's current well, as on the lab's page.

## The run the figures read

`pinned_runs.CONTENT_SERIES_RUN` names it: `rebuild-20261212__response-real`, the folder
`<data root>/replay_content/models_content_series/rebuild-20261212__response-real/` (`paths.content_series_run_dir()`), and its
held-out stage is `heldout/folds5_block5_reml_models5ff84635/` in that folder (`pinned_runs.CONTENT_SERIES_HELDOUT`,
`paths.series_heldout_dir("content")`). These read it: Figures 5 and 6 (`generate_figure05.py`, `generate_figure06.py`),
Supplementary Figure S5 (`generate_supp_figure05.py`), and the behavior summary's content values
(`reported/behavior/content_series.py`, `reported/behavior/inputs.py`). It is the run of the rebuild of 2026-12-12, on the
rebuilt tables and the table of models by place; its values are reported (the lead, 2026-12-13), each
pending only for its own reason (a stale table, a unit of the fit without a value), and `make release-check` fails if
the manuscript cites a pending one.

The plan (`run.json`) records these settings, every one the `plan` command's default: all animals, kinds `swr` and
`no_swr`, all 24 models of the table, fits by `animal`, `--weak-prior-sd` 2.0, `--axis-constant-s` 0.1, `--seed` 0 and
`--n-draws` 2000; it was planned at commit 8467ec2e with a clean tree, and no session is left out. The plan command is not
stored, so it is written from these settings and `fit_content_series.py plan --help` (`plan` is its own subcommand;
`--help` without it lists only `cohort` and `fit`). The launcher is the one of every series (`launch_series.py` launches
the family its plan names). The stages, devices, resume rules and the examples with a simulated response are in
[rate_series.md](rate_series.md), "How to run"; the examples there are simulated runs, the commands below are those of the
real run.

```bash
S=scripts/replay_models
python $S/content/fit_content_series.py plan --run-id rebuild-20261212 --response real --allow-real-response
R=$CSR_PROCESSED_DATA_DIR/replay_content/models_content_series/rebuild-20261212__response-real
python $S/launch_series.py --run-dir $R --allow-real-response \
    --stages cohort fit read rates summarize checks checks_summary \
    --gpus <free cards> --workers-per-gpu 1 --cores-per-worker 4 --mem-fraction 0.9 --go
python $S/launch_series.py --run-dir $R --allow-real-response \
    --stages read rates summarize checks checks_summary heldout heldout_summary \
    --gpus <free cards> --workers-per-gpu 1 --cores-per-worker 4 --mem-fraction 0.9 --go
python $S/content/assess_content_series.py heldout_summary --run-dir $R --allow-real-response --device cpu
python $S/content/fit_content_series.py manifest --run-dir $R
python $S/verify_series_fits.py --run-dir $R
```

On 2026-12-17 the `rates` stage (all ten pieces) and the `summarize` stage were run again at commit b6bf0637 (clean;
the pieces' and the tables' records), so that the successive overlap (`summaries/successive_overlap.parquet` and its
table over the animals) holds the four pairings of kinds that Figure 6e draws; `summarize --overwrite` rewrote every
summary table, the others from the same fits. The cohorts, the fits, their readings and checks and the held-out stage
were not remade, and the run's `manifest.json` (written on 2026-12-13) does not list that commit. The summarize
command is the one its tables record; the rates pieces' records hold no command line, so its line is written from the
script's options (`--overwrite` runs finished pieces again; the pieces' records list the outputs removed before
they started):

```bash
python $S/content/read_content_series.py rates --run-dir $R --overwrite --allow-real-response
python $S/content/read_content_series.py summarize --run-dir $R --overwrite --allow-real-response
```

The launcher flags are those of the stored launch scripts (`<run>/launch/*.sh`): one worker on each card, with four cores
and nine tenths of the card's memory, because an animal's fit needs the card (two and four workers per card ran out of
memory). The first launch ran on two cards; more fit-only workers (`fit_content_series.py fit --run-dir $R
--allow-real-response`, one per free card) joined it, and the second launch ran the later stages and the held-out stage
on eight cards. The held-out settings are the scripts' defaults (5 folds, blocks of 5 visits, REML in each fold, every
model a gain reads), which the settings folder's name records. Its summary first stopped on the comparison of the
reduced form with one drift curve on the far wells, which the check of nested models did not read as nested; after the
fix (`Comparison.replaced`, `series_comparison.nesting_error`) it was run alone at commit 32072f30, as a stage that
reads only stored scores may be (`series_pieces.STAGES_OF_STORED_OUTPUTS`), and the manifest written again. The check
of every stored fit passed for all 240 fits (`verified_fits.json`).

## The validation

Simulated outcomes on the real rows (`content.simulation`): the events, their durations and every
covariate are the real ones; only the shares are drawn, and the fits are the series' own fitter on them. The
noise reproduces, per kind and event-length class, the share of events with all content on one arm, the share
with three or more arms, and the sum of squared shares (long SWR events are not fully reproduced: real ones
split content more evenly over a few arms); the coded place levels differ by day by the measured amount
(`PLACE_DAY_SD`: the current arm's; the previous arm's stands in for the near well and trunk); No SWR events of
one visit share a visit-level deviation. Every term planted by place is the term's planted curve or level
times the place's factor (`PLACE_FACTORS`), so that a term attached to the wrong place shows.

Scenarios: `nothing` (the baselines, the place levels and the clock curves by place), `every_effect` (the
terms of `joint`: not the uncertainty, the first visit or the relative value), `places_only` (the reward on this visit and its
curves by place, the current well's levels), and one member of each overlapping group planted alone
(`familiarity_only`, `recency_only`, `patch_switch_only`, `first_visit_only`, `history_only`, `value_only`,
`surprise_only`, `relative_value_only`, `drift_only`, `rule_change_only`, `reward_curve_only`, `before_switch_only`,
`uncertainty_only`: the slope on the visited far wells, no recency curve). `content.simulation.truth_table`
gives a truth for every estimand of `ESTIMANDS` and every curve, by place (a place level's truth is at the unit's
mean mix of the centered 0/1 variables: the planted level plus each such level times its unit mean); a fitted
share's truth is NaN for a
kind drawn with a visit deviation (its average shift of the softmax has no closed form). The tests recover
each term by place from its planted value with the real fitter
(`tests/analysis/replay_models/content/test_simulation.py`, `test_each_term_by_place_is_recovered` and the
curves' recoveries). The validation's measures are estimate less truth, coverage of intervals and of whole
curves, how often a term with nothing planted is called an effect, and how often one member of a group is
taken for another.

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
  the scores count the events clamped and the largest clamp, `n_arrival_clamped` and `max_arrival_clamp_s`). An event that reads an arm level of its session or a place level of
  its day that the training fit left out is not scored, and is counted with the reason.
- Gain: the fuller model's score less the smaller model's, per held-out event scored by both; positive when
  the fuller model predicts held-out events better.
- Readings, as in the rate series (`content.comparison.COMPARISONS`): each base step; each question alone
  against its parent; each question with every other term in the model (the joint model against the joint
  model without the question's terms; `Q-value`'s smaller model also drops the surprise terms, which read the
  value, and its reading is the joint model without the surprise against that); value against reward history
  (the rival reading); and groups: the reward on this visit (C4 against C2), the slow curves (the drift and
  the rule-change curves by place), the alternative model `joint:prev` against `joint`, and `joint` against
  each reduced form (the one drift curve on the far wells read as nested: it is the joint model's four
  drift curves by place, all equal, `Comparison.replaced`). "Recent visits and patch switch" (decision C12;
  "Arms not visited recently" until 2026-12-13, when the lead had the label name the patch-switch curves too) is
  `Q-recency-and-switch`'s adjusted reading: `joint` against `joint` without the recency curve (with its two `never:<place>` terms) and the
  patch-switch curves (`NOT_VISITED_RECENTLY`, its entry `NOT_VISITED_RECENTLY_ENTRY`). Each variant of `joint` is read against `joint` (`joint:first-visit` as a rival,
  not nested), and `joint:first-visit` also against `joint` without the patch-switch curves
  (`FIRST_VISIT_STEP`: whether the step itself helps); `joint:unc-visited against joint` is the uncertainty
  beyond recency. The models a gain reads are `content.comparison.compared_models()` (40); the drop-one and
  group models and the reduced forms are fitted in the held-out stage only.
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
- SWR against No SWR (the lead, 2026-12-13): `gain_summary` gives each comparison that both kinds have a
  third row, `kind` "SWR minus No SWR": each unit's SWR gain less its No SWR gain, summarized by the same
  rule, with `n_animals_positive` the animals whose difference is above zero, the units one kind lacks
  counted as "no row of a kind" (the shared rule, [rate_series.md](rate_series.md), "The held-out
  comparison"). A `gain_summary` made before 2026-12-13 has none; the `heldout_summary` stage makes it
  again from the stored scores, without refitting a fold.

The entries drawn and reported are declared once (`content.comparison.HELDOUT_ENTRIES`): S5p draws
every entry, Figure 5's held-out cells (one in each panel) those its text tests (`content.comparison.FIGURE5_HELDOUT_ENTRIES`; Figure 4i and 5e until the lead split the content figure in two, 2026-12-04, and the one panel 5h until 2026-12-19), and Figure 6g the previous event's two terms, each its adjusted reading (`PREVIOUS_EVENT_TERM_ENTRIES`: `joint:prev` against `joint:prev` without `prev_self_arm`, and without `prev_other_arm`; since 2026-12-17, the lead; before, the previous-event entry of `HELDOUT_ENTRIES`), and the behavior summary reports these two besides the entries, each read from the run's pinned held-out stage (`pinned_runs.CONTENT_SERIES_HELDOUT`, `paths.series_heldout_dir`; a run named on the command line: its one stage, `series_run_reader.only_heldout_dir`).
The first-visit step is read on its own as well (`content.comparison.FIRST_VISIT_STEP`: `joint:first-visit`
against `joint` without the patch-switch curves, as the rate series' first-visit step): it is drawn in no
held-out panel and reported as `content_series_heldout_first_visit_*` (question 3.27). The steps themselves,
on each place, are drawn in Figure 5a (Figure 5f until 2026-12-19) and reported as `content_series_first_visit_<place>_swr`, `_no_swr` and
`_difference` (with `_low`, `_high`, `_animals_same_sign` and `_animals`; the place's `first_visit:<s>` of
`joint:first-visit`, read as the place values of `joint` are).
The behavior summary reports the animal fits' gains (`content_series_heldout_*`,
`reported/behavior/content_series.py`), for each kind (`content_series_heldout_<word>_swr`, `_no_swr`) and
for SWR less No SWR (`content_series_heldout_<word>_difference`, with `_low`, `_high`, `_animals_positive`
and `_animals`: each animal's difference in held-out gain, then summarized); a stored summary without the
difference row gives the kinds' values, and the entries whose difference it lacks are counted and named in
`content_series_heldout_differences_not_stored`, as an entry it does not hold is. A stage of a run by animal
alone (the default) is complete without day units. A stage of a run with day fits whose day units were not scored (the pinned draft) is read only when
every planned animal has a gain for every entry and kind, and its values are then pending with that reason.

## Goodness of fit

Each stored fit of the base model and of the model with every term is checked at each unit
(`assess_content_series.py checks`). The predicted shares are rebuilt from the fit and compared with the
observed shares; every standard error treats visits as the independent units and nothing else.

- Observed against predicted share by covariate cell (`in_model` marks the axes the model has a term for;
  `content.checks.residual_axes`: the place, the arm and the current well; the clocks, the reward, the drift
  and the count after a rule change on each place's rows; the recency on the visited wells of each place that has them, one axis each; the history and familiarity on the far
  wells; the switch curves on the rows each applies to; the event's length on each place's rows, a check
  only), and in cells of the predicted share (calibration). A cell with few visits has a standard error that is too
  small; each cell carries its counts. The calibration's `n_cells` counts the cells with a standardized
  value; those without one are counted apart (`n_cells_without_value`).
- Dispersion: the Pearson statistic per event against its expectation under one draw (also by the event's
  length and by the place of the arm with its largest predicted share, `top_place`). Below 1: the shares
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
