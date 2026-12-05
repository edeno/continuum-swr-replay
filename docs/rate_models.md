# Replay event-rate models

How often the non-local events start, as opposed to what they represent (their
content, [models_table.md](models_table.md)).

> **The old rate models are retired (2026-11-29).** The per-stop family
> (Family A), the per-bin ladder (Family B, M0 to M9r), the history models, the
> SWR-contrast rate ladders (G, S) and the uncertainty rate model (MU) were
> removed, with their runners, their reported values and their figures. The
> list of what was removed, and what replaces each part, is in
> [history/2026-module-moves.md](history/2026-module-moves.md). Their stored
> outputs under `Processed-Data/replay_content/models_per_bin_rate/` and
> `models_per_stop_rate/` are kept on disk; no supported code reads them.
> No rate value is reported at present: question 3.3 of the question list is
> "not computed"; the rate series is planned to answer it.

## The visit rate model

`src/continuum_swr_replay/analysis/replay_models/rate/visit_rate.py` fits the
rate of event starts on the in-visit time bins of
`src/continuum_swr_replay/analysis/replay_models/visit_design.py`
(`visit_timebins`, 15 ms): Poisson with the offset `log(exposure)`, one fit for
each unit of the fit (a recording day or an animal) and each kind (SWR, No SWR),
each session with its own intercept, by the shared fitter (`analysis/regression/`).
A bin's exposure is the time in which an event start can be recorded: its
length less the time inside an event of either kind and the dead time after
each event's end, 2 ms (one decode sample: the sample after an event's last
sample is below the threshold, and a start recorded at a sample stands for a
crossing in the sample interval before it, so a start recorded 4 ms after the
end, the minimum gap, has the second 2 ms as its at-risk time;
`parameters.NON_LOCAL_DEAD_TIME_S`, `parameters.NON_LOCAL_MIN_GAP_S`; the
lead, 2026-11-30: "ok take 4 ms out", then "Okay 2 ms"). So a rate is the
starts per second of time in which a start can be recorded.
The module docstring gives the terms, the settings and the cohort step. Its
statistics are in `rate/visit_rate_statistics.py`, its simulated response
(events drawn forward on the real visits) in `rate/simulated_response.py` and
`rate/forward_draw.py` ([rate_series.md](rate_series.md)).

The rate questions are asked by a series of models in three layers
([rate_series.md](rate_series.md), which mirrors `visit_rate.MODELS`): the base
B0 to B7 (session; the arrival curve `s(t_arr)`; the outcome `rew`; the
reward-effect curve `s(t_arr, by = rew)`; the leaving curve `s(t_leave)`; the
history of the same and of the other kind; one level for each well), one model for each question (the
base and that question's term), and the joint model. `rew` is 1 from the pump
onset of this visit on, 0 before it and 0 on a visit with no reward; the outcomes
of earlier visits are the reward history (lag 1 the visit before; +1/2 a reward,
-1/2 an omission, 0 where the session has no such visit). The reward effect at a
time since arrival is the coefficient of `rew` (the mean effect over the unit's
rewarded bins, each bin once) plus the reward-effect curve. Where no visit with
no reward has data, the reward effect compares the rows after the pump only with
those before it, and where neither has data the penalty sets the curve; each
point of the curve carries the visits and at-risk seconds of the three states (a
visit with no reward, a rewarded visit before the pump, after it).

Every curve over time is on the log axis `log(t + 0.1 s)` (0.05 and 0.25 s are
the sensitivity pair), and is reported in seconds at points even on that axis.
An animal's fit chooses each curve's stiffness by REML; a day's fit holds the
stiffness its animal's fit chose (lead, 2026-11-29: "Animal stiffness"). The
coefficient of `rew` has the weak penalty (prior SD 2; 1 and 4 beside it). Each
unit's design is built on its own rows. The bands of a unit are conditional on
the chosen stiffness, and the band across units resamples the units' estimates:
no correction for the choice of the stiffness is implemented. Every model of
the series builds; no real fit of the series has been read. The decisions are in the thirty-second round of
`docs/design/2026-11-20-regression-convention-and-figure04.md`.

## Model-free rates on the visit clocks

`rate/visit_clock_curves.py` (run by
`scripts/replay_models/rate/describe_visit_clocks.py`) gives the event starts per
at-risk second on the visit clocks, for each kind and animal, with no model.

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

`rate/series_checks.py` binds these checks to a fit of the rate series
(`series_checks(fit, cohort)`, the fit and the cohort rows it was made from):
for every unit of the fit, one row of the time-rescaling test, and the
residuals along the series' covariates (the two clocks, also split by the
reward state; the reward state; the visit index, the axis of time in the
session; the ten past outcomes; value and uncertainty, in deciles of the
visits' values before any fill, the same for every model; the counts since
the rule change and the patch switch; the lag of the most recent past event
of each kind and the number of past events; whether the bin holds the end of
an event), each marked `in_model` when the model has a term on it, so that a
term the model lacks is seen. The cells are the curve tables' cells where the
series has a grid.

How to read the residual tables (simulation, 200 data sets of a fitted correct
model; the numbers are in the docstring of `series_checks.py`): the cells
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
[design/2026-11-20-regression-convention-and-figure04.md](design/2026-11-20-regression-convention-and-figure04.md)).

### Calibration of the history models

Simulation only. The scripts of the simulations that this page cites are in
the project's research folder, which git does not track; the validation
study will replace them by scripts in the repository. Scripts and outputs:
`.claude/research/2026-11-20-regression-prototypes/rate_series_checks_calibration/`
(`calibrate_history.py`, outputs `history_<source>_<case>_a<a>_r<r>.txt`; the
left-edge rows from a copy of the code with that rule, `end_bin_ct.py` and the
outputs named in the slow test). Both kinds have the base rate `r` and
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
  `test_series_checks.py::test_the_true_history_model_passes_under_continuous_time_draws`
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
first at-risk instant), 200 sessions (seeds 9100 to 9299) per row. Script:
`.claude/research/2026-11-20-regression-prototypes/rate_cross_kind_calibration/cross_kind_ct.py`,
outputs `cross_kind_ct_r<r>_a<a>_b<b>.txt` there. The mutant reads the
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
`test_series_checks.py::test_the_true_cross_kind_history_passes_under_continuous_time_draws`
pins the rule at `r, a, b` = 0.3, 0.0, 2.0 on three of these sessions.

`src/continuum_swr_replay/visualization/model_check_plots.py` draws the KS plot,
the Q-Q plot, the rescaled-interval autocorrelation and the cumulative residual
of one fit.

## The event-history terms

The history terms of the series (B5, B6) are in `rate/event_history.py`: a
P-spline over `log(lag + c)` from each past event's end to the bin's first
at-risk instant (from the dead time, 2 ms, the shortest lag that can occur, to
5 s), summed over the past events of the bin's visit within 5 s, held at zero
at 5 s ([rate_series.md](rate_series.md), "The event history").

## Time at the well by outcome

`rate/stop_statistics.py` gives how long the analyzed immobility of a
well-anchored stop lasts after a rewarded and after an omitted outcome
(`dwell_statistics`) and the share of stops still immobile 2 s and 4 s after
they began (`still_immobile_fraction`). The behavior summary reports them
(`reported/behavior/stops.py`); they answer question 3.11 of the question list.
