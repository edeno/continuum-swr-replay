# Retired model families (2026-12)

**History.** On 2026-12-05 the lead retired the older behavior model families and the code
only they used, so that a reader of this repository meets only the code that leads to the
paper. This page says, for each retired part, what question it asked, what it was made of,
which questions of the question list (`src/continuum_swr_replay/reported/questions.py`) its
values answered, and what answers the question now. It is not current instruction.

The code is in the repository's history: every file named here exists at commit
`e68b34815` (master before the retirement), and `git show e68b34815:<path>` prints it.
Their stored outputs under `Processed-Data/` were left on disk; no supported code reads
them. `tests/repository/test_doc_paths_resolve.py` does not check the paths on this page.
Paths below are under `src/continuum_swr_replay/` unless they start with `scripts/` or
`tests/`.

The models that replace them are the rate series ([../rate_series.md](../rate_series.md)),
the content series ([../content_series.md](../content_series.md)) and the mPFC series
([../mpfc_series.md](../mpfc_series.md)).

## The content ladders (arm, patch and leaf-only)

- **Question.** Which arms (or patches) does an event's content favor, and which features of
  the task (current and previous arm, reward on the arm, its value and its uncertainty)
  shape that, fitted one session at a time as a ladder of conditional-Poisson models M0 to
  M6 (and the patch ladder P0 to P3, the patch-switch ladder PS0 to PS3).
- **Code.** `analysis/replay_models/model_specs.py` (every ladder), `content/cohort.py`,
  `content/session_fits.py`, `content/fit_outputs.py`, `content/model_comparison.py`,
  `content/model_checking.py`, `visualization/replay_content_plots.py`; runner
  `scripts/replay_models/content/fit_replay_content_models.py`, figures
  `scripts/replay_models/content/generate_replay_content_figures.py` and
  `scripts/figures/generate_supp_pipeline_data_flow.py` (the old ladder's data flow, one event
  through to the M3 coefficients).
- **Questions.** 3.1, 3.7 (the leaf-only ladder) and the trunk shares of 3.1.
- **Now.** The content series: the arm levels and roles of its base (C0, C1), the
  reward-history, value, recency and familiarity terms (Q-history, Q-value, Q-recency, C6)
  and Q-uncertainty; questions 3.22 to 3.26. Figure 4 draws the leaf and trunk shares.

## The SWR contrast and the breadth contrast

- **Question.** Does content differ between SWR and non-SWR events once each kind's arm
  baseline is accounted for: one pooled ladder per session with `is_swr` crossed with each
  term, as direct (length-adjusted) and total effects, and how widely an event spreads its
  content over arms (the Dirichlet-multinomial breadth contrast).
- **Code.** The contrast rungs of `model_specs.py`, `contrast_aggregation.py` (the audited
  per-term aggregation), `content/dirichlet_multinomial.py`; runner
  `scripts/replay_models/content/fit_swr_contrast_content.py`; figure
  `scripts/figures/plot_swr_contrast_coefs.py`.
- **Questions.** 3.1, 3.2, 3.6, 3.7.
- **Now.** The content series fits the two kinds apart and compares them by the difference of
  their fits; its `:len` variants give the direct estimand and the plain models the total one
  ([../content_series.md](../content_series.md)). The within-event concentration contrast has
  no counterpart (not answered by the new code); the series' checks report the dispersion of
  each kind.

## The estimator comparison

- **Question.** Do the content conclusions hold under three estimators (the conditional
  Poisson on shares, on bin counts, and the Dirichlet-multinomial)?
- **Code.** `content/estimator_comparison.py`; runner
  `scripts/replay_models/content/compare_content_estimators.py`.
- **Questions.** 3.1, 3.6, 3.7.
- **Now.** Not answered by the new code: the series has one estimator, the grouped softmax on
  each event's shares, validated on simulated data.

## The uncertainty horse race

- **Question.** Within an arm, does content follow the arm's reward uncertainty or its value?
- **Code.** `content/uncertainty_content.py`; runner
  `scripts/replay_models/content/analyze_uncertainty_content.py`; figure
  `scripts/figures/generate_uncertainty_content_figure.py`.
- **Questions.** 3.7.
- **Now.** The content series' Q-value and Q-uncertainty models and the variants
  `joint:unc` and `joint:unc-visited` of its joint model (question 3.26).

## The event-source ladders

- **Question.** Is the content of events found by SWR- or MUA-anchored detection (the
  ContFrag decode) shaped like that of the non-local events, and does choice prediction differ
  by event source?
- **Code.** Runner `scripts/replay_models/content/compare_event_source_models.py`, with the
  ladders above and the choice suite below.
- **Questions.** 3.4 (its choice block).
- **Now.** Not answered by the new code.

## The descriptive content statistics and the content simulation

- **Question.** Plain shares of content on the trunk arms and the leaf arms, over sessions and
  animals; simulated posteriors through the real arm mapping, to test the old fitters.
- **Code.** `content/content_statistics.py`, `content/simulation.py`.
- **Questions.** 3.1 (the trunk shares).
- **Now.** `content/plain_shares.py` and Figure 4 (the plain shares);
  `content/content_series_simulation.py` (the series' validation). The two synthetic-track
  helpers the tables' tests use moved to `tests/support/`.

## The choice suite

- **Question.** Does content predict the next choice beyond behavior (a conditional logit of
  the next arm), does content during a stop line up with the arm visited next (against a
  circular-shift null), does content shift around patch switches, and does content with the
  outcome predict staying or leaving?
- **Code.** `analysis/replay_models/choice/` (`choice_prediction.py`, `retrospective.py`,
  `shuffles.py`, `switch_analysis.py`, `stay_leave.py`); runners
  `scripts/replay_models/choice/run_retrospective_alignment.py`,
  `scripts/replay_models/choice/run_stay_leave.py`; check `scripts/checks/summarize_stage6_fdr.py`.
- **Questions.** 3.4 (choice), 3.5 (stay or leave).
- **Now.** Not answered by the new code: no series model has a term that looks at the next
  choice (the timing rule refuses a covariate that references the future). The event-table
  metrics it read (`event_tables/retrospective_metrics.py`) stay, with their tests.

## The ripple-power model (coupling)

- **Question.** Does an event's mean ripple power depend on the recent patch-switch rate, the
  previous outcome or the reward prediction error?
- **Code.** `analysis/replay_models/coupling/swr_power.py`; runner
  `scripts/replay_models/coupling/fit_swr_power_model.py`.
- **Questions.** 3.8.
- **Now.** For the binary SWR or no-SWR class, the rate series' model of the kind given an
  event ([../rate_series.md](../rate_series.md), "The kind given an event"). Graded ripple
  power as a response is not answered by the new code.

## The stop statistics

- **Question.** How long does the animal stay immobile at a well after a reward and after an
  omission?
- **Code.** `analysis/replay_models/rate/stop_statistics.py`, `reported/behavior/stops.py`.
- **Questions.** 3.11.
- **Now.** Not answered by the new code.

## The model-free visit-clock rates

- **Question.** The event starts per at-risk second on the visit clocks, by kind and animal,
  with no model.
- **Code.** `analysis/replay_models/rate/visit_clock_curves.py`; runner
  `scripts/replay_models/rate/describe_visit_clocks.py`.
- **Questions.** None.
- **Now.** `rate/plain_rates.py` (`observed_rates`), Figure 3.

## The shared machinery of the old ladders

- **What.** The conditional-Poisson and logit fitters and their diagnostics (`fitting.py`,
  `_fit_diagnostics.py`), the frozen complete-case cohort and its drop audit
  (`common_cohort.py`, `cohort_audit.py`), the audited contrast aggregation
  (`contrast_aggregation.py`), which rung pairs an information criterion can compare
  (`fit_comparability.py`), the ladders (`model_specs.py`, mirrored by the retired
  `docs/models_table.md`), and the across-session coefficient statistics of
  `coefficient_statistics.py` (all but `group_range`, which the older mPFC summary reads).
  Checks: `scripts/checks/compare_regression_to_current_fitters.py`,
  `scripts/checks/summarize_cohort_audits.py`, `scripts/checks/audit_event_patch_fraction.py`,
  and the model part of `scripts/checks/freeze_regression_baseline.py`. Plots that nothing
  reached: `visualization/glm_plots.py`, `visualization/model_check_plots.py`,
  `visualization/session_tables/`.
- **Questions.** Those of the families above.
- **Now.** The shared fitter (`analysis/regression/`): its penalized Newton fit, its record of
  dropped rows by reason, its collinearity and separation checks; held-out gains with a
  same-rows check (`series_comparison.py`) in place of information criteria. The two
  fitter-parity tests now compare the shared fitter with statsmodels directly.

## The documents of the retired families

- **What.** `docs/models_table.md` (the ladders in R notation), `docs/rate_models.md` (its point-process
  checks and their calibration moved to [../rate_series.md](../rate_series.md); its other sections described
  retired code or repeated the rate series' page), `docs/design/model_history.md`,
  `docs/design/content_model_design.md`, `docs/design/content_estimator_comparison.md` and
  `docs/design/2026-07-13-content-rate-uncertainty-model-ladders.md`. What an outside reader of the content
  series still needs from them (why the response is a per-event share, why there is no last-rewarded-arm
  term, which estimand the `:len` variants give) is in [../content_series.md](../content_series.md), "The
  form"; the covariate timing rule is in [../rate_series.md](../rate_series.md), "Covariate timing".
- **Now.** All are in the repository's history at `e68b34815`.

## The ContFrag chain (added to the retirement by the lead, 2026-12-05)

- **What it was.** A second decoder, the two-state Continuous-Fragmented classifier (no Local or No-Spike
  state), run on every epoch; its events were defined from outside, by the SWR or by high MUA, and it had its
  own replay-content tables (event, event × arm, event × patch and stop tables for SWR- and MUA-labeled
  events), built to compare the content of events found by another event source with that of the non-local
  events.
- **Code.** `analysis/contfrag/` (`data_aggregation.py`, `result_loading.py`, `posterior_analysis.py`,
  `tables.py`, `prepare_data.py`); the decode runner `scripts/decoding/run_decoding_contfrag.py`; the table
  scripts `scripts/tables/prepare_contfrag_replay_content_data.py`, `assemble_contfrag_shards.py` and
  `refresh_contfrag_behavioral_covariates.py`; `decoding.config.contfrag_classifier_classes`,
  `decoding.transitions.contfrag_transition_settings`; `paths.contfrag_replay_content_dir`; the
  `tables.contfrag.*` runs of `scripts/workflows/run_refits.py` and the ContFrag parts of
  `scripts/checks/table_parity.py` and `scripts/tables/write_regeneration_manifest.py`.
- **Questions.** None of the question list; its tables were read only by the retired content ladders' event-source runs and the event-source suite.
- **Now.** Not answered by the new code. The non-local decode's own Continuous and Fragmented states (Figure
  3d reads `Non-Local_Fragmented_prob` of the non-local decode) are unaffected. The shared decode code
  (`scripts/decoding/_decode_runner.py`, `decoding/fit.py`, `decoding/identifiers.py` with its `_contfrag`
  suffix, `decoding/files.py`) and the table code's ContFrag branches (the event-table helpers that took an
  event source) stay, because the non-local decode and tables run through them. The stored ContFrag decodes
  and tables were left on disk. The code is in the repository's history at `e68b34815`.

## The regression package's simulation engine (added to the retirement by the lead, 2026-12-05)

- **What it was.** A general engine in the shared fitter's package: it drew an outcome from a planted truth
  on a model's own rows, fitted each data set by the real fit and reduced the estimates over units, to
  measure bias and coverage. Its one scenario list was the declared-penalty rule (one fixed log penalty per
  per-session smooth), a rule the series do not use (they choose each curve's penalty by REML at the animal
  and hold it at the day).
- **Code.** `analysis/regression/simulation.py`; `scripts/checks/run_simulations.py`,
  `scripts/checks/simulate_declared_penalty.py`; their tests and fixed-seed fixtures
  (`tests/analysis/regression/data/numpy_reference/simulation_engine.json`,
  `simulation_declared_penalty.json`); `test_visit_rate.py::test_the_engine_fits_each_unit_as_the_real_fit_does`
  and `test_sessions.py::test_the_declared_penalty_recovers_a_planted_curve`.
- **Questions.** None.
- **Now.** Each series is simulated by its own runner on the real rows and by the real fit
  (`rate/simulated_response.py` and `forward_draw.py`, `content/content_series_simulation.py`,
  `mpfc/mpfc_series_simulation.py`); `scripts/checks/simulate_interval_coverage.py` checks the interval rule.
  `analysis/regression/calibration.py` (the declared penalty for a target edf) stays, because the fitter's
  reference cases (`scripts/checks/_regression_reference.py`) and its timing script read it. The code is in the
  repository's history at `e68b34815`.

## The event-onset table (added to the retirement by the lead, 2026-12-05)

- **What it was.** A canonical table with one row per event onset (SWR, non-local, MUA) inside an
  immobility stop, with the time since the stop's onset, the time since the last pump and the interval to
  the next onset in the stop, for an autocorrelation and the numerator of a within-stop time course.
- **Code.** `analysis/event_tables/timebin_tables.py` (`build_event_onset_table`),
  `scripts/tables/build_timebin_tables.py`, the name `event_onset` in `paths.CANONICAL_TABLES` and its row
  key in `tables/covariate_registry.py`, the `tables.timebin` run of `scripts/workflows/run_refits.py`, and its
  step in `scripts/checks/table_parity.py`.
- **Questions.** None; only exploratory scripts read it.
- **Now.** The rate series builds its own in-visit time bins (`replay_models/visit_design.py`,
  `visit_timebins`). The stored table was left on disk. The code is in the repository's history at
  `e68b34815`.

## The exploratory scripts (added to the retirement by the lead, 2026-12-05)

- **What they were.** `scripts/exploratory/`: unsupported one-off scripts (diagnostics, ad hoc plots,
  verification checks, one-time table edits), with a few tests that pinned some of them.
- **Questions.** None.
- **Now.** Not part of the paper's path. The folder is in the repository's history at `e68b34815`.

## The pipeline schematic (added to the retirement by the lead, 2026-12-05)

- **What it was.** `scripts/figures/generate_supp_pipeline_schematic.py`, a free-standing schematic of
  the analysis pipeline that no figure, test or document of the paper used.
- **Now.** In the repository's history at `e68b34815`.
