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
The module docstring gives the terms, the settings and the cohort step. Its
statistics are in `rate/visit_rate_statistics.py`, its simulation in
`rate/visit_rate_simulation.py` and `rate/visit_rate_scenarios.py`.

The rate questions are asked by a series of models in three layers
([rate_series.md](rate_series.md), which mirrors `visit_rate.MODELS`): the base
B0 to B6 (session; the arrival curve `s(t_arr)`; the outcome `rew`; the
reward-effect curve `s(t_arr, by = rew)`; the leaving curve `s(t_leave)`; the
history of the same and of the other kind), one model for each question (the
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
no correction for the choice of the stiffness is implemented. Built now: B0 to
B4; the other models wait for their terms. No real fit of the series has been
read. The decisions are in the thirty-second round of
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
  model gives `p (1 - p)`).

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
term is missing. The calibration for history models with events drawn in
steps finer than a bin is not done yet: with the model's present rule, the
at-risk time after an event's end inside a bin has no history of that event,
and the axis of the bins that hold an end shows this directly.

`src/continuum_swr_replay/visualization/model_check_plots.py` draws the KS plot,
the Q-Q plot, the rescaled-interval autocorrelation and the cumulative residual
of one fit.

## History checks

`rate/history_checks.py` checks the event-history columns of a rate design that
the caller names: `lag_support` (how many event starts each lag's coefficient is
estimated from if history had no effect) and `anchor_collinearity` (the first
canonical correlation between a history block counted from the past events'
starts and one counted from their ends). The lag windows are
`N_HISTORY_LAGS`, `N_HISTORY_BASIS`, `N_CROSS_LONG_LAGS` and `N_CROSS_LONG_BASIS`
in `analysis/behavior/design_constants.py`, and the basis is
`analysis/behavior/history_basis.py`.
The history terms of the series (B5, B6) are in `rate/event_history.py`: a
P-spline over `log(lag + c)` from each past event's end, summed over the past
events of the bin's visit within 5 s ([rate_series.md](rate_series.md), "The
event history").

## Time at the well by outcome

`rate/stop_statistics.py` gives how long the analyzed immobility of a
well-anchored stop lasts after a rewarded and after an omitted outcome
(`dwell_statistics`) and the share of stops still immobile 2 s and 4 s after
they began (`still_immobile_fraction`). The behavior summary reports them
(`reported/behavior/stops.py`); they answer question 3.11 of the question list.
