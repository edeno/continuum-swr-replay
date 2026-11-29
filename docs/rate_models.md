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
(`visit_timebins`): Poisson with the offset `log(exposure)`, one fit for each
unit of the fit (a recording day or an animal) and each kind (SWR, No SWR), by
the shared fitter (`analysis/regression/`). The module docstring gives the
terms, the settings and the cohort step. Its statistics are in
`rate/visit_rate_statistics.py`, its simulation in `rate/visit_rate_simulation.py`
and `rate/visit_rate_scenarios.py`.

A series of models is planned on it, one step for each question, each step
adding one term. A step is in this file when its code exists.

## Model-free rates on the visit clocks

`rate/visit_clock_curves.py` (run by
`scripts/replay_models/rate/describe_visit_clocks.py`) gives the event starts per
at-risk second on the visit clocks, for each kind and animal, with no model.

## Point-process checks

`rate/model_checks.py` checks a fitted rate model as a point process, on a
generic bin frame (one row per bin of one fit: the event count, the fitted
expected count, the piece of time the intensity is integrated over, and the
columns that put the bins in time order; the module docstring states the
interface).

- **The time-rescaling test** (Brown et al. 2002). If the fitted conditional
  intensity is correct, the waiting times between events, rescaled by the
  integrated intensity, are those of a unit-rate Poisson process: uniform after
  the transform (the KS plot and the Q-Q plot on the diagonal) and independent
  (a flat autocorrelation of the rescaled waiting times).
  `time_rescaling_check` gives the KS statistic, whether it is inside the 95 %
  band (`1.36 / sqrt(n_events)`), the largest autocorrelation at a lag other
  than zero, and the mean and largest expected count of a bin. The math is
  `non_local_detector.model_checking.sorted_spikes` (`TimeRescaling`), with the
  correction of Wiener (2003) for short pieces and pieces of different lengths.
- **The integrand is the expected count** of a bin, `exp(linear predictor) *
  exposure`, not the rate: `TimeRescaling` integrates with unit spacing, so a
  bin's integral must be its rate times its width. A short last bin of a piece
  then has its correct small weight.
- **Bins that expect many events.** The test uses only whether a bin has an
  event. When a bin expects more than a few hundredths of an event, a correct
  model can fall outside the band (measured on synthetic data; the module
  docstring gives the numbers), so `max_expected_count` is reported beside the
  test.
- **The cumulative residual** (`cumulative_residuals`): the running sum of the
  event indicator less the expected count, in time order. A drift shows a
  structure the model does not have, for example a slow change over the
  session.

`src/continuum_swr_replay/visualization/model_check_plots.py` draws the KS plot,
the Q-Q plot, the rescaled-ISI autocorrelation and the cumulative residual of one
fit.

## History checks

`rate/history_checks.py` checks the event-history columns of a rate design that
the caller names: `lag_support` (how many event starts each lag's coefficient is
estimated from if history had no effect) and `anchor_collinearity` (the first
canonical correlation between a history block counted from the past events'
starts and one counted from their ends). The lag windows are
`N_HISTORY_LAGS`, `N_HISTORY_BASIS`, `N_CROSS_LONG_LAGS` and `N_CROSS_LONG_BASIS`
in `analysis/behavior/design_constants.py`, and the basis is
`analysis/behavior/history_basis.py`.

## Time at the well by outcome

`rate/stop_statistics.py` gives how long the analyzed immobility of a
well-anchored stop lasts after a rewarded and after an omitted outcome
(`dwell_statistics`) and the share of stops still immobile 2 s and 4 s after
they began (`still_immobile_fraction`). The behavior summary reports them
(`reported/behavior/stops.py`); they answer question 3.11 of the question list.
