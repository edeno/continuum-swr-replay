# Where moved code went (2026)

**History.** The package and the scripts were reorganized twice in 2026, in October and
in November. This file records where every moved, renamed or split module and script
went, for code outside this repository (notebooks, old scripts) and for outputs whose
provenance records an old path. It is not current instruction: the layout today is in
[../README.md](../README.md) ("Code layout") and [../../scripts/README.md](../../scripts/README.md).
There are no compatibility shims: an old import path raises `ModuleNotFoundError`.
The section "Dated audits the docs once cited" lists the dated audits the indexes once cited.

An old path is marked "(removed: ...)". `tests/repository/test_doc_paths_resolve.py`
skips this file (and the dated design specs, `docs/design/20*-*.md`), so neither the
old nor the new paths here are checked; they were correct when each section was
written.

## Package modules, 2026-11

The replay and behavior packages of `analysis/` became one package,
`analysis/behavior/`, with the subpackages `covariates/`, `tables/`, `rate/`,
`content/` and `choice/`, and the publication-figure helpers moved into
`visualization/`. Every module kept its file name. There are no compatibility
shims. Paths are under `src/continuum_swr_replay/`.

| Old module | New home |
|---|---|
| `analysis/behavior/_spatial_bandit_rl.py` (removed: moved) | `analysis/behavior/covariates/_spatial_bandit_rl.py` |
| `analysis/behavior/qvals_table.py` (removed: moved) | `analysis/behavior/covariates/qvals_table.py` |
| `analysis/replay/__init__.py` (removed: moved) | `analysis/behavior/__init__.py` |
| `analysis/replay/_fit_diagnostics.py` (removed: moved) | `analysis/behavior/_fit_diagnostics.py` |
| `analysis/replay/_helpers.py` (removed: moved) | `analysis/behavior/_helpers.py` |
| `analysis/replay/_tables_common.py` (removed: moved) | `analysis/behavior/tables/_tables_common.py` |
| `analysis/replay/bouts.py` (removed: moved) | `analysis/behavior/tables/bouts.py` |
| `analysis/replay/choice_prediction.py` (removed: moved) | `analysis/behavior/choice/choice_prediction.py` |
| `analysis/replay/coefficient_statistics.py` (removed: moved) | `analysis/behavior/coefficient_statistics.py` |
| `analysis/replay/cohort_audit.py` (removed: moved) | `analysis/behavior/cohort_audit.py` |
| `analysis/replay/content_response.py` (removed: moved) | `analysis/behavior/content_response.py` |
| `analysis/replay/content_statistics.py` (removed: moved) | `analysis/behavior/content/content_statistics.py` |
| `analysis/replay/contrast_aggregation.py` (removed: moved) | `analysis/behavior/contrast_aggregation.py` |
| `analysis/replay/covariate_timing.py` (removed: moved) | `analysis/behavior/covariate_timing.py` |
| `analysis/replay/covariates/__init__.py` (removed: moved) | `analysis/behavior/covariates/__init__.py` |
| `analysis/replay/covariates/candidate_arm.py` (removed: moved) | `analysis/behavior/covariates/candidate_arm.py` |
| `analysis/replay/covariates/clocks.py` (removed: moved) | `analysis/behavior/covariates/clocks.py` |
| `analysis/replay/covariates/context.py` (removed: moved) | `analysis/behavior/covariates/context.py` |
| `analysis/replay/covariates/definitions.py` (removed: moved) | `analysis/behavior/covariates/definitions.py` |
| `analysis/replay/covariates/history/__init__.py` (removed: moved) | `analysis/behavior/covariates/history/__init__.py` |
| `analysis/replay/covariates/history/_common.py` (removed: moved) | `analysis/behavior/covariates/history/_common.py` |
| `analysis/replay/covariates/history/diagnostics.py` (removed: moved) | `analysis/behavior/covariates/history/diagnostics.py` |
| `analysis/replay/covariates/history/reward_history.py` (removed: moved) | `analysis/behavior/covariates/history/reward_history.py` |
| `analysis/replay/covariates/history/value_block.py` (removed: moved) | `analysis/behavior/covariates/history/value_block.py` |
| `analysis/replay/covariates/history/value_uncertainty.py` (removed: moved) | `analysis/behavior/covariates/history/value_uncertainty.py` |
| `analysis/replay/covariates/history/visit_recency.py` (removed: moved) | `analysis/behavior/covariates/history/visit_recency.py` |
| `analysis/replay/covariates/interactions.py` (removed: moved) | `analysis/behavior/covariates/interactions.py` |
| `analysis/replay/design_constants.py` (removed: moved) | `analysis/behavior/design_constants.py` |
| `analysis/replay/dirichlet_multinomial.py` (removed: moved) | `analysis/behavior/content/dirichlet_multinomial.py` |
| `analysis/replay/duration_aware_history.py` (removed: moved) | `analysis/behavior/rate/duration_aware_history.py` |
| `analysis/replay/duration_history_simulation.py` (removed: moved) | `analysis/behavior/rate/duration_history_simulation.py` |
| `analysis/replay/fit_outputs.py` (removed: moved) | `analysis/behavior/content/fit_outputs.py` |
| `analysis/replay/fit_provenance.py` (removed: moved) | `runs/fit_provenance.py` (by way of `analysis/behavior/`) |
| `analysis/replay/fitting.py` (removed: moved) | `analysis/behavior/fitting.py` |
| `analysis/replay/history_kernel_statistics.py` (removed: moved) | `analysis/behavior/rate/history_kernel_statistics.py` |
| `analysis/replay/learning.py` (removed: moved) | `analysis/behavior/choice/learning.py` |
| `analysis/replay/model_checking.py` (removed: moved) | `analysis/behavior/content/model_checking.py` |
| `analysis/replay/model_comparison.py` (removed: moved) | `analysis/behavior/content/model_comparison.py` |
| `analysis/replay/model_specs.py` (removed: moved) | `analysis/behavior/model_specs.py` |
| `analysis/replay/per_bin_design.py` (removed: moved) | `analysis/behavior/per_bin_design.py` |
| `analysis/replay/per_bin_rate_model.py` (removed: moved) | `analysis/behavior/rate/per_bin_rate_model.py` |
| `analysis/replay/per_stop_rate_model.py` (removed: moved) | `analysis/behavior/rate/per_stop_rate_model.py` |
| `analysis/replay/prepare_data.py` (removed: moved) | `analysis/behavior/tables/prepare_data.py` |
| `analysis/replay/rate_fit_statistics.py` (removed: moved) | `analysis/behavior/rate/rate_fit_statistics.py` |
| `analysis/replay/retrospective.py` (removed: moved) | `analysis/behavior/choice/retrospective.py` |
| `analysis/replay/ridge_history_cv.py` (removed: moved) | `analysis/behavior/rate/ridge_history_cv.py` |
| `analysis/replay/shuffles.py` (removed: moved) | `analysis/behavior/choice/shuffles.py` |
| `analysis/replay/simulation.py` (removed: moved) | `analysis/behavior/content/simulation.py` |
| `analysis/replay/spatial.py` (removed: moved) | `analysis/behavior/covariates/spatial.py` |
| `analysis/replay/spatial_mapping.py` (removed: moved) | `analysis/behavior/spatial_mapping.py` |
| `analysis/replay/stop_statistics.py` (removed: moved) | `analysis/behavior/rate/stop_statistics.py` |
| `analysis/replay/summaries.py` (removed: moved) | `analysis/behavior/tables/summaries.py` |
| `analysis/replay/switch_analysis.py` (removed: moved) | `analysis/behavior/choice/switch_analysis.py` |
| `analysis/replay/table_contracts.py` (removed: moved) | `analysis/behavior/tables/table_contracts.py` |
| `analysis/replay/tables_arm_patch.py` (removed: moved) | `analysis/behavior/tables/tables_arm_patch.py` |
| `analysis/replay/tables_event.py` (removed: moved) | `analysis/behavior/tables/tables_event.py` |
| `analysis/replay/tables_stop.py` (removed: moved) | `analysis/behavior/tables/tables_stop.py` |
| `analysis/replay/timebin_tables.py` (removed: moved) | `analysis/behavior/tables/timebin_tables.py` |
| `analysis/replay/trajectory.py` (removed: moved) | `analysis/behavior/tables/trajectory.py` |
| `analysis/replay/uncertainty.py` (removed: moved) | `analysis/behavior/tables/uncertainty.py` |
| `analysis/replay/uncertainty_content.py` (removed: moved) | `analysis/behavior/content/uncertainty_content.py` |
| `figure_utilities.py` (removed: moved) | `visualization/figure_utilities.py` |

The sweep results the detection summary reads moved beside the summaries:

| Old path | New path |
|---|---|
| `docs/design/replay_detection_comparison/detection_controls_summary.csv` (removed: moved) | `paper/reported/inputs/detection/detection_controls_summary.csv` |
| `docs/design/replay_detection_comparison/detection_heldout_summary.csv` (removed: moved) | `paper/reported/inputs/detection/detection_heldout_summary.csv` |
| `docs/design/replay_detection_comparison/detection_sweep_summary.csv` (removed: moved) | `paper/reported/inputs/detection/detection_sweep_summary.csv` |
| `docs/design/replay_detection_comparison/memoryless_comparison_recording.json` (removed: moved) | `paper/reported/inputs/detection/memoryless_comparison_recording.json` |
| `docs/design/replay_detection_comparison/reference_check_summary.csv` (removed: moved) | `paper/reported/inputs/detection/reference_check_summary.csv` |

## Run plumbing moved to runs/, 2026-11-12

What a runner writes and reads about its own run (sidecars, manifests, epoch
filters) moved out of `analysis/` into `runs/`. Paths are under
`src/continuum_swr_replay/`.

| Old home | New home |
|---|---|
| `analysis/behavior/fit_provenance.py` (removed: moved) | `runs/fit_provenance.py` |
| `analysis/pfc/runner_support.filter_epoch_info`, `read_session_list` (removed: moved) | `runs/cli.py` |
| `analysis/pfc/runner_support.matching_sidecar`, `remove_bundle` (removed: moved) | `runs/fit_provenance.py` |
| `analysis/pfc/runner_support.is_nonempty_file` (removed: moved) | `runs/io.py` |
| `analysis/pfc/runner_support.json_safe` (removed) | `runs/io.json_ready` |
| `analysis/pfc/gpu.py` (removed: moved) | `runs/device.py` |
| `reported/mpfc/inputs.table_hashes` (removed: moved) | `runs/staleness.py` |
| `analysis/behavior/contrast_aggregation.load_per_sd_scale`, `load_fit_time_sd_reference` (removed: moved) | `runs/fit_provenance.py` |
| `analysis/behavior/covariates/qvals_table.run_build_qvals_table`, `_fetch_model_df` (removed: moved) | `scripts/behavior/build_qvals_table.py`; the table steps it calls stay in `qvals_table` (`prepare_model_values`, `build_animal`, `stop_mapping_agreement`, `require_complete_mapping`, `standardize_qvals_table`) |
| `analysis/behavior/tables/prepare_data.run_prepare_data`, `populate_behavioral_context_cache`, `build_stop_table_scope` and the session loop (removed: moved) | `scripts/tables/prepare_replay_content_data.py`; the per-session build and the corpus steps stay in `prepare_data` (`_process_session` renamed `build_session_tables`; `assemble_canonical_tables`, `standardize_event_arm`) |
| `analysis/behavior/tables/prepare_data.assemble_replay_content_shards`, `assemble_replay_stop_shards` (removed: moved) | `scripts/tables/assemble_replay_content_shards.py` |
| `analysis/behavior/tables/prepare_data.find_sessions`, `read_disjoint_shards`, `_publish_canonical_tables`; `analysis/contfrag/prepare_data.find_sessions`, `publish_contfrag_tables` (removed: moved) | `scripts/tables/_table_runner.py` (`find_sessions`, `read_disjoint_shards`, `publish_replay_tables`, `find_contfrag_sessions`, `publish_contfrag_tables`) |
| `analysis/contfrag/prepare_data.build_contfrag_tables`, `assemble_contfrag_shards`, `refresh_contfrag_behavioral_covariates` (removed: moved) | `scripts/tables/prepare_contfrag_replay_content_data.py`, `assemble_contfrag_shards.py`, `refresh_contfrag_behavioral_covariates.py`; the per-session builds stay in `contfrag/prepare_data` (`_process_session` renamed `build_contfrag_session_tables`, `_rebuild_session` renamed `rebuild_contfrag_session_tables`; the event-patch projection the three drivers repeated is `contfrag_event_patch_table`) |

## Calculations moved out of scripts, 2026-11

Later in November the calculations a script did itself moved into the package; the
scripts still exist and call them. Paths are under `src/continuum_swr_replay/analysis/`
unless they start with `scripts/`.

| Where the code was | Where it is |
|---|---|
| `behavior/content/model_comparison.py`: `why_not_comparable` and its column lists | `behavior/fit_comparability.py` (new) |
| `scripts/behavior/coupling/fit_swr_power_model.py`: the per-session fit, the post-outcome gate, the cohort record and the printed statistics | `behavior/coupling/swr_power.py` (new subpackage) |
| `scripts/behavior/rate/fit_swr_contrast_rate.py` (the post-outcome covariate mask) and `fit_uncertainty_rate.py` (the bin gate after the outcome) | `behavior/rate/post_outcome.py` (new): `mask_post_outcome_covariates`, `gate_bins_after_outcome`, `retained_time_course_support` |
| `scripts/behavior/content/fit_swr_contrast_content.py`: each rung's cohort and the per-session fit loop | `behavior/content/cohort.py` (`contrast_fit_cohort`) and `behavior/content/session_fits.py` (`fit_contrast_ladder`, `fit_contrast_session`, `resolve_concentration_cols`) |
| `scripts/behavior/content/fit_replay_content_models.py`: `_fit_conditional_logit_robustness` | `behavior/content/session_fits.py` (`fit_conditional_logit_robustness`, `LOGIT_SKIP_COLUMNS`) |
| `scripts/behavior/content/compare_content_estimators.py`: the per-fit rows, the AIC difference, the identifiability rule, the summary and the animal bootstrap | `behavior/content/estimator_comparison.py` (new) |
| `scripts/detection/_report.py` and `report_inventory_comparison.py`: `pool_sessions`, `summed`, `ratio`, `session_names` and the counts and cells tables | `inventory_comparison/pooling.py` (new) |
| `scripts/detection/measure_event_start_and_rest_theta.py`: `measure_epoch`'s computation | `hippocampus/start_and_rest_theta.py` (new): `start_and_rest_theta` |
| `scripts/detection/sweep_memoryless_detection.py` and `sweep_memoryless_controls.py`: their `summarize` functions | `hippocampus/memoryless_sequence/sweep_summaries.py` (new): `replay_sweep_summary`, `controls_summary` |
| `scripts/detection/sweep_memoryless_heldout.py`: its `summarize` function | `inventory_comparison/heldout.py` (`heldout_summary`) |

## Summary builders split by subject, 2026-11-12

The two largest summary builders became packages, one module per subject. Every
function kept its name and its body, and each value's `function` is unchanged;
the package's `summarize` and `default_inputs` are what
`scripts/reported/summarize.py` calls. Paths are under `src/continuum_swr_replay/`.

| Old module | New home |
|---|---|
| `reported/behavior.py` (removed: split) | `reported/behavior/__init__.py` (`summarize`); `reported/behavior/inputs.py` (`BehaviorInputs`, `default_inputs`, `fit_staleness`, `_read_per_bin_fits`); `reported/behavior/common.py` (`TAGS`, `_gate_note`, `_require`); `reported/behavior/rate.py` (`per_bin_values`, `per_bin_detail_values`, `per_stop_values`, `rate_contrast_separation_values`, `rate_contrast_audit_values`, `cohort_audit_values`); `reported/behavior/history.py` (`duration_aware_history_values`); `reported/behavior/stops.py` (`stop_table_values`); `reported/behavior/content.py` (`content_contrast_values`, `breadth_derived_values`, `estimator_values`, `leaf_values`, `horserace_values`, `trunk_values`, `current_arm_paired_values`); `reported/behavior/choice.py` (`choice_values`, `stay_leave_values`); `reported/behavior/coupling.py` (`power_values`) |
| `reported/mpfc.py` (removed: split) | `reported/mpfc/__init__.py` (`summarize`); `reported/mpfc/inputs.py` (`MpfcInputs`, `default_inputs`, `staleness`; `table_hashes`, since moved to `runs/staleness.py`; `STEM` and `read_sidecars`, since moved to `analysis/pfc/bundle_files.py` as `MPFC_STEM` and `read_sidecars`); `reported/mpfc/common.py` (`TAGS`, `ANIMAL_WORDS`, `CLASS_LABELS`); `reported/mpfc/population.py` (`cohort_values`, `estimator_values`, `prior_binding_values`, `called_fraction_values`, `null_geometry_values`, `overlap_and_effect_values`); `reported/mpfc/timing.py` (`timing_values`); `reported/mpfc/swr_without_replay.py` (`swr_without_replay_values`; `SWR_WITHOUT_REPLAY_CURVES`, since moved to `analysis/pfc/population_statistics.py`); `reported/mpfc/followups.py` (`marked_family_values`, `stop_context_values`, `followup_values`, `marked_family_staleness`, `stop_context_staleness`); `reported/mpfc/rate_cutoff.py` (`rate_cutoff_check_values`, `CHECK_FIRING_RATE_HZ`) |

## Package modules, 2026-10

The code-organization branch (`470a393..2e55b21b`) moved, renamed or split the
modules below. **There are no compatibility shims**: the old import paths raise
`ModuleNotFoundError`, so code outside this repo (notebooks, old scripts) must update
its imports. Paths are under `src/continuum_swr_replay/`; the import path is the file
path with `/` as `.` and no `.py`. An old path is marked "(removed: …)" so the
doc-path test does not look for it. The source of truth is
`git diff -M --name-status 470a393..2e55b21b -- src/`.

| Old module | New home |
|---|---|
| `analysis/hippocampus/swr_source.py` (removed: split) | `analysis/events/analysed_time.py` (the analyzed-time read point: `excluded_intervals`, `with_swr_source`, `artifact_event_drops`, `swr_event_labels`, …) and `analysis/events/swr_source.py` (the SWR inventory read: `SWR_INVENTORY_RUN_ID`, `ARTIFACT_INTERVALS_RUN_ID`, `read_swr_inventory`, `swr_events`, `SwrSourceError`, …). `ARTIFACT_INTERVALS_ROOT` is now `paths.artifact_intervals_root()`; `SWR_INVENTORY_ROOT` is `paths.swr_inventory_root()`; `SWR_SOURCE_TABLES` is in `tables/io.py` |
| `analysis/hippocampus/artifacts/io.py` (removed: moved) | `analysis/events/artifact_intervals.py` |
| `analysis/hippocampus/artifacts/masks.py` (removed: split) | `analysis/events/artifact_masks.py` (`PADDING_S`, `core_class`, `artifact_intervals`, the signature sets); the generic interval functions (`merge_intervals`, `interval_mask`, `subtract_intervals`, `masked_seconds`, `pad_intervals`, `overlaps_intervals`, `covered_seconds`) are in `intervals.py` |
| `analysis/hippocampus/event_table.py` (removed: moved) | `analysis/events/classified_table.py` |
| `analysis/hippocampus/event_detection.py` (removed: moved) | `analysis/events/nonlocal_detection.py` |
| `analysis/hippocampus/event_eligibility.py` (removed: moved) | `analysis/events/eligibility.py` |
| `analysis/hippocampus/event_immobility.py` (removed: moved) | `analysis/events/immobility.py` |
| `analysis/hippocampus/epoch_normalizers.py` (removed: moved) | `analysis/events/epoch_normalizers.py` |
| `analysis/hippocampus/memoryless_sequence/statistics.py` (removed: renamed) | `analysis/hippocampus/memoryless_sequence/window_statistics.py` |
| `analysis/hippocampus/swr_inventories.py` (removed: renamed) | `analysis/hippocampus/swr_detectors.py` (it runs the four direct SWR detectors) |
| `analysis/replay/cohort_selection.py` (removed: moved) | `analysis/events/cohort_selection.py` |
| `analysis/inventory_comparison/intervals.py` (removed: moved) | `intervals.py` |
| `analysis/pfc/glm.py` (removed: split) | `analysis/pfc/design.py`, `analysis/pfc/event_sets.py`, `analysis/pfc/fit.py`, `analysis/pfc/matched_control.py`, `analysis/pfc/modulation.py` and `analysis/pfc/session.py` (`process_neuron`, `run_session`); `get_spikecount_per_time_bin` is in `intervals.py`. Git does not detect the rename: `git log --follow -M30% -- src/continuum_swr_replay/analysis/pfc/session.py` reaches the history of `glm.py` |
| `analysis/replay/posterior_io.py` (removed: moved) | `load_conditional_posterior` is in `analysis/hippocampus/posterior_analysis.py` |
| `analysis/replay/covariate_registry.py` (removed: moved) | `tables/covariate_registry.py` |
| `analysis/replay/event_ids.py` (removed: moved) | `tables/event_ids.py` |
| `analysis/replay/standardization.py` (removed: moved) | `tables/standardization.py` |
| `analysis/replay/versions.py` (removed: moved) | `tables/versions.py` |
| `decode_files.py` (removed: moved) | `decoding/files.py` |
| `decoding_transitions.py` (removed: moved) | `decoding/transitions.py` |
| `decoding_common.py` (removed: split) | `decoding/config.py` (`DecodingConfig`, `NonLocalDecodingConfig`); `decoding/files.py` (`results_exist`); `analysis/hippocampus/decode_masks.py` (`hpc_decode_masks`, `HpcDecodeMasks` and the other HPC decode-mask functions); `runs/batch.py` (`run_batch`, `setup_logger`, `release_nwb_files`, `raise_open_file_limit`); `runs/cli.py` (`parse_run_id`, `RUN_ID_PATTERN`, `add_common_args`, `filter_epoch_info`); `tables/io.py` (`write_atomically`); `runs/io.py` (`write_json`, `replace_outputs`); `runs/provenance.py` (`provenance_record`) |
| `table_io.py` (removed: moved) | `tables/io.py`; `sha256_file` is in `runs/io.py` |
| `table_parity.py` (removed: moved) | `tables/parity.py`; `BASENAME_TO_TABLE` and `CANONICAL_TABLE_BASENAMES` are in `paths.py` |
| `session_keys.py` (removed: moved) | `tables/session_keys.py` |
| `types.py` (removed: renamed) | `data_types.py` |
| `visualization/session_tables.py` (removed: split) | the `visualization/session_tables/` package, so the import path is unchanged: `plot_session_tables`, `register_panel` and the panel lists are in its `__init__.py`; the private panel code is in `visualization/session_tables/_common.py`, `visualization/session_tables/arm_covariates.py`, `visualization/session_tables/patch_covariates.py`, `visualization/session_tables/responses.py` and `visualization/session_tables/stop_covariates.py` |

Names that left a module that still exists:

- `COLORS` and `CONTFRAG_COLORS`: from `parameters.py` to `visualization/palettes.py`.
- `kay_version_check`: from `swr_inventories.py` (now
  `analysis/hippocampus/swr_detectors.py`) to `analysis/inventory_comparison/kay_version.py`.
- `parse_nwb_filename`, `parse_epoch_identifier`, `format_epoch_identifier`, `EpochKey`,
  `DEFAULT_SWR_DEFINITION`, `DEFAULT_TRAINING_TYPE` and `OTHER_RIPPLE_DETECTORS`: from
  `data_loaders/utils.py` to `decoding/identifiers.py`, which also took `decode_identifier`
  from `decoding/files.py` and `TrainingType` from `parameters.py` (2026-10-25).
- `DETECTOR_CONFIG` and `CONTFRAG_DETECTOR_CONFIG` (class names as strings) left
  `parameters.py`; `decoding/config.py`'s `nonlocal_detector_classes()` and
  `contfrag_classifier_classes()` return the classes themselves (2026-10-25).

Renamed functions: `inventory_comparison.adapters.swr_inventory` is now
`swr_detector_inventory` (it reads any one of the four SWR detectors' inventories).

New `src/` modules that took code out of `scripts/`: `analysis/hippocampus/detection_inputs.py`
(the detection runners' shared inputs), `analysis/behavior/content/fit_outputs.py` (the content
fitter's output naming), and functions added to `analysis/behavior/choice/learning.py` (Stage 6's
role summary) and `analysis/behavior/contrast_aggregation.py` (the contrast-content cohort
assembly). Script moves are listed below ("Scripts, 2026-10").

The detection-comparison and memoryless-sweep scripts stopped importing one another
(2026-10-25); what they shared moved here: `analysis/inventory_comparison/inventory_run.py`
(the inventory run's roster, comparisons, grid, decode path and table layout, taken from
`run_inventory_comparison.py`; its private `_speed_trace` is now `speed_trace`),
`analysis/inventory_comparison/feature_run.py` (the event features run's tables, from
`run_event_features.py`, and `read_inputs`, from `report_event_features.py`),
`event_populations` and `without_baseline_rows` added to
`analysis/inventory_comparison/populations.py`, `decode_marks` added to
`analysis/hippocampus/detection_inputs.py` (from `run_carey_detection.py`),
`visualization/inventory_examples.py` (from `generate_inventory_examples.py`; its private
`_label` is now `detector_label`), `analysis/hippocampus/memoryless_sequence/sweep.py`,
`sweep_controls.py` and `comparison_simulation.py` (from the two sweeps and
`generate_memoryless_comparison.py`), `runs/device.py` (`xla_flags` and its flags, from
`run_memoryless_detection.py`, and `default_jax_platforms`), `select_analysed_epochs` added to
`runs/cli.py`, `described_commit` added to `runs/provenance.py` (the sweeps' `git_commit`), and
`REMOTE_CM` added to `analysis/constants.py` (from `analyze_event_spike_evidence.py`).

## Scripts, 2026-11

`rate/`, `content/` and `coupling/` moved under `behavior/`, and `qa/` split
into `workflows/` (runners that run other scripts) and `checks/` (audits,
parity checks and doc writers). The two choice runners then moved from the top
of `behavior/` into `behavior/choice/`, beside `analysis/behavior/choice/`; the
fit sidecars they wrote before the move record the old path in `cli`. Nothing
is left at the old paths.

| Old path | New path |
|---|---|
| `scripts/behavior/run_retrospective_alignment.py` (removed: moved) | `scripts/behavior/choice/run_retrospective_alignment.py` |
| `scripts/behavior/run_stay_leave.py` (removed: moved) | `scripts/behavior/choice/run_stay_leave.py` |
| `scripts/content/analyze_content_occupancy.py` (removed: moved) | `scripts/behavior/content/analyze_content_occupancy.py` |
| `scripts/content/analyze_uncertainty_content.py` (removed: moved) | `scripts/behavior/content/analyze_uncertainty_content.py` |
| `scripts/content/compare_content_estimators.py` (removed: moved) | `scripts/behavior/content/compare_content_estimators.py` |
| `scripts/content/compare_event_source_models.py` (removed: moved) | `scripts/behavior/content/compare_event_source_models.py` |
| `scripts/content/fit_replay_content_models.py` (removed: moved) | `scripts/behavior/content/fit_replay_content_models.py` |
| `scripts/content/fit_swr_contrast_content.py` (removed: moved) | `scripts/behavior/content/fit_swr_contrast_content.py` |
| `scripts/content/generate_replay_content_figures.py` (removed: moved) | `scripts/behavior/content/generate_replay_content_figures.py` |
| `scripts/content/quantify_swr_overlap_geometry.py` (removed: moved) | `scripts/behavior/content/quantify_swr_overlap_geometry.py` |
| `scripts/coupling/fit_swr_power_model.py` (removed: moved) | `scripts/behavior/coupling/fit_swr_power_model.py` |
| `scripts/qa/_memoryless_reference.py` (removed: moved) | `scripts/checks/_memoryless_reference.py` |
| `scripts/qa/_report.py` (removed: moved) | `scripts/checks/_report.py` |
| `scripts/qa/audit_event_patch_fraction.py` (removed: moved) | `scripts/checks/audit_event_patch_fraction.py` |
| `scripts/qa/audit_stop_table_reward_history.py` (removed: moved) | `scripts/checks/audit_stop_table_reward_history.py` |
| `scripts/qa/check_data_availability.py` (removed: moved) | `scripts/checks/check_data_availability.py` |
| `scripts/qa/check_fit_provenance.py` (removed: moved) | `scripts/checks/check_fit_provenance.py` |
| `scripts/qa/compare_memoryless_to_reference.py` (removed: moved) | `scripts/checks/compare_memoryless_to_reference.py` |
| `scripts/qa/compare_to_golden_baseline.py` (removed: moved) | `scripts/checks/compare_to_golden_baseline.py` |
| `scripts/qa/compute_hpc_raw_stats.py` (removed: moved) | `scripts/checks/compute_hpc_raw_stats.py` |
| `scripts/qa/diagnose_trial_detection.py` (removed: moved) | `scripts/checks/diagnose_trial_detection.py` |
| `scripts/qa/freeze_regression_baseline.py` (removed: moved) | `scripts/checks/freeze_regression_baseline.py` |
| `scripts/qa/mutation_check.py` (removed: moved) | `scripts/checks/mutation_check.py` |
| `scripts/qa/run_quality_metrics.py` (removed: moved) | `scripts/checks/run_quality_metrics.py` |
| `scripts/qa/run_refits.py` (removed: moved) | `scripts/workflows/run_refits.py` |
| `scripts/qa/summarize_cohort_audits.py` (removed: moved) | `scripts/checks/summarize_cohort_audits.py` |
| `scripts/qa/summarize_stage6_fdr.py` (removed: moved) | `scripts/checks/summarize_stage6_fdr.py` |
| `scripts/qa/table_parity.py` (removed: moved) | `scripts/checks/table_parity.py` |
| `scripts/qa/write_epoch_register_doc.py` (removed: moved) | `scripts/checks/write_epoch_register_doc.py` |
| `scripts/qa/write_pipeline_map.py` (removed: moved) | `scripts/checks/write_pipeline_map.py` |
| `scripts/rate/fit_cross_history_rate.py` (removed: moved) | `scripts/behavior/rate/fit_cross_history_rate.py` |
| `scripts/rate/fit_cross_history_ridge_cv.py` (removed: moved) | `scripts/behavior/rate/fit_cross_history_ridge_cv.py` |
| `scripts/rate/fit_duration_aware_history_rate.py` (removed: moved) | `scripts/behavior/rate/fit_duration_aware_history_rate.py` |
| `scripts/rate/fit_per_bin_rate_models.py` (removed: moved) | `scripts/behavior/rate/fit_per_bin_rate_models.py` |
| `scripts/rate/fit_per_stop_rate_models.py` (removed: moved) | `scripts/behavior/rate/fit_per_stop_rate_models.py` |
| `scripts/rate/fit_swr_contrast_rate.py` (removed: moved) | `scripts/behavior/rate/fit_swr_contrast_rate.py` |
| `scripts/rate/fit_uncertainty_rate.py` (removed: moved) | `scripts/behavior/rate/fit_uncertainty_rate.py` |
| `scripts/rate/plot_model_checking.py` (removed: moved) | `scripts/behavior/rate/plot_model_checking.py` |
| `scripts/rate/plot_per_bin_rate_models.py` (removed: moved) | `scripts/behavior/rate/plot_per_bin_rate_models.py` |
| `scripts/rate/plot_per_bin_rate_summary.py` (removed: moved) | `scripts/behavior/rate/plot_per_bin_rate_summary.py` |
| `scripts/rate/plot_uncertainty_rate.py` (removed: moved) | `scripts/behavior/rate/plot_uncertainty_rate.py` |

## Scripts, 2026-10

`scripts/` was regrouped by pipeline on 2026-10-20. Nothing is left at the old paths;
outputs written before the move still record the old path in their provenance.
An old path is marked "(removed: moved)" so the doc-path test does not look for it.

| Old path | New path |
|---|---|
| `scripts/decoding/run_swr_detection.py` (removed: moved) | `scripts/detection/run_swr_detection.py` |
| `scripts/decoding/run_carey_detection.py` (removed: moved) | `scripts/detection/run_carey_detection.py` |
| `scripts/decoding/run_memoryless_detection.py` (removed: moved) | `scripts/detection/run_memoryless_detection.py` |
| `scripts/decoding/run_artifact_detection.py` (removed: moved) | `scripts/detection/run_artifact_detection.py` |
| `scripts/qa/run_inventory_comparison.py` (removed: moved) | `scripts/detection/run_inventory_comparison.py` |
| `scripts/qa/report_inventory_comparison.py` (removed: moved) | `scripts/detection/report_inventory_comparison.py` |
| `scripts/qa/run_event_features.py` (removed: moved) | `scripts/detection/run_event_features.py` |
| `scripts/qa/report_event_features.py` (removed: moved) | `scripts/detection/report_event_features.py` |
| `scripts/qa/run_state_evidence.py` (removed: moved) | `scripts/detection/run_state_evidence.py` |
| `scripts/qa/sweep_memoryless_detection.py` (removed: moved) | `scripts/detection/sweep_memoryless_detection.py` |
| `scripts/qa/sweep_memoryless_controls.py` (removed: moved) | `scripts/detection/sweep_memoryless_controls.py` |
| `scripts/qa/sweep_memoryless_heldout.py` (removed: moved) | `scripts/detection/sweep_memoryless_heldout.py` |
| `scripts/qa/analyze_event_spike_evidence.py` (removed: moved) | `scripts/detection/analyze_event_spike_evidence.py` |
| `scripts/decoding/prepare_replay_content_data.py` (removed: moved) | `scripts/tables/prepare_replay_content_data.py` |
| `scripts/decoding/prepare_contfrag_replay_content_data.py` (removed: moved) | `scripts/tables/prepare_contfrag_replay_content_data.py` |
| `scripts/decoding/regenerate_stop_table.py` (removed: moved) | `scripts/tables/regenerate_stop_table.py` |
| `scripts/rate/fit_swr_power_model.py` (removed: moved) | `scripts/behavior/coupling/fit_swr_power_model.py` |
| `scripts/decoding/build_timebin_tables.py` (removed: moved) | `scripts/tables/build_timebin_tables.py` |
| `scripts/decoding/assemble_replay_content_shards.py` (removed: moved) | `scripts/tables/assemble_replay_content_shards.py` |
| `scripts/decoding/assemble_contfrag_shards.py` (removed: moved) | `scripts/tables/assemble_contfrag_shards.py` |
| `scripts/decoding/convert_tables_to_parquet.py` (removed: moved) | `scripts/tables/convert_tables_to_parquet.py` |
| `scripts/decoding/write_regeneration_manifest.py` (removed: moved) | `scripts/tables/write_regeneration_manifest.py` |
| `scripts/decoding/refresh_contfrag_behavioral_covariates.py` (removed: moved) | `scripts/tables/refresh_contfrag_behavioral_covariates.py` |
| `scripts/qa/compare_pfc_cohorts.py` (removed: moved) | `scripts/pfc/compare_pfc_cohorts.py` |
| `scripts/qa/compare_pfc_fitters.py` (removed: moved) | `scripts/pfc/compare_pfc_fitters.py` |
| `scripts/qa/check_pfc_ridge_lambda0.py` (removed: moved) | `scripts/pfc/check_pfc_ridge_lambda0.py` |
| `scripts/qa/measure_pfc_null_geometry.py` (removed: moved) | `scripts/pfc/measure_pfc_null_geometry.py` |
| `scripts/qa/diagnose_pfc_event_definition.py` (removed: moved) | `scripts/pfc/diagnose_pfc_event_definition.py` |
| `scripts/qa/memoryless_reference.py` (removed: moved) | `scripts/checks/_memoryless_reference.py` (2026-10-25: a module, not a script) |

## Runners renamed, 2026-10-17

The two behavior analyses left `scripts/pfc/` and took names for what they do. Their
output files keep the stage names.

| Old path | New path |
|---|---|
| `scripts/pfc/run_stage5b_retrospective.py` (removed: renamed) | `scripts/behavior/choice/run_retrospective_alignment.py` ("Stage 5B"; at the top of `scripts/behavior/` until 2026-11) |
| `scripts/pfc/run_stage6_learning.py` (removed: renamed) | `scripts/behavior/choice/run_stay_leave.py` ("Stage 6"; at the top of `scripts/behavior/` until 2026-11) |

## Data files moved, 2026-10-23

`qvals_table` and its standardization reference moved from `models_per_bin_rate/` to the
root of `replay_content/`, and the per-event ripple-power model to its own folder,
`models_per_event_swr_power/`. Nothing is left at the old `models_per_bin_rate/` paths
(the "Phase D disk move" entry of
the code-organization plan, not kept in the repository).

## Dated audits the docs once cited

These point-in-time audits are no longer in the repository (see the last section). The indexes and
`docs/rate_models.md` cited them until 2026-11-12; they no longer do, because the rule
each one checked is in a design doc and the current numbers are in `paper/reported/`.
A design doc may still name one as its dated source. Their numbers describe the data
of their date.

- 2026-09-06-rate-refit-arrival-clock.md
  — the rate refit that added the arrival clock; why the retired per-lag reward step
  was not a like-for-like comparison.
- 2026-09-12-rate-cohort-atwell.md
  — the rate ladders on the three stop cohorts (218 sessions), when the well-anchored
  cohort became the canonical one (`docs/design/cohort_and_timing_rules.md`, removed on 2026-12-05 with that cohort).
- 2026-09-13-stage5b-stage6-atwell.md
  — the retrospective alignment and the stay/leave analysis moved onto that cohort.
- 2026-09-14-pfc-atwell-cohort.md
  and 2026-09-15-pfc-canonical-rerun.md
  — the mPFC unit GLM moved onto that cohort, then rerun on the canonical event table.
- 2026-09-19-pfc-marked-family-summary.md
  — the population summary of the 2026-09-19 marked-family corpus
  (`docs/design/pfc_marked_model_family.md`, "Artifacts"; that doc was removed with the older mPFC
  analysis on 2026-12-05, see the last section).

## Package modules, 2026-11-13

`analysis/behavior/` was split in three, in data-flow order: `analysis/behavior/` keeps
what the animal did (`covariates/`, `design_constants.py`, `spatial_mapping.py`, and the
new `history_basis.py`); `analysis/event_tables/` takes the canonical tables (the old
`tables/` subpackage and `content_response.py`); `analysis/replay_models/` takes the
Part 3 models (`rate/`, `content/`, `coupling/`, `choice/`) and the fitting machinery
they share. The stuttering table modules were renamed and `choice/learning.py` became
`choice/stay_leave.py`. The `analysis.behavior` package no longer re-exports names
(its PEP 562 table is gone): import each name from the module that defines it. There
are no compatibility shims. Paths are under `src/continuum_swr_replay/`.

| Old module | New home |
|---|---|
| `analysis/behavior/_fit_diagnostics.py` (removed: moved) | `analysis/replay_models/_fit_diagnostics.py` |
| `analysis/behavior/choice/__init__.py` (removed: moved) | `analysis/replay_models/choice/__init__.py` |
| `analysis/behavior/choice/choice_prediction.py` (removed: moved) | `analysis/replay_models/choice/choice_prediction.py` |
| `analysis/behavior/choice/learning.py` (removed: moved) | `analysis/replay_models/choice/stay_leave.py` |
| `analysis/behavior/choice/retrospective.py` (removed: moved) | `analysis/replay_models/choice/retrospective.py` |
| `analysis/behavior/choice/shuffles.py` (removed: moved) | `analysis/replay_models/choice/shuffles.py` |
| `analysis/behavior/choice/switch_analysis.py` (removed: moved) | `analysis/replay_models/choice/switch_analysis.py` |
| `analysis/behavior/coefficient_statistics.py` (removed: moved) | `analysis/replay_models/coefficient_statistics.py` |
| `analysis/behavior/cohort_audit.py` (removed: moved) | `analysis/replay_models/cohort_audit.py` |
| `analysis/behavior/common_cohort.py` (removed: moved) | `analysis/replay_models/common_cohort.py` |
| `analysis/behavior/content/__init__.py` (removed: moved) | `analysis/replay_models/content/__init__.py` |
| `analysis/behavior/content/cohort.py` (removed: moved) | `analysis/replay_models/content/cohort.py` |
| `analysis/behavior/content/content_statistics.py` (removed: moved) | `analysis/replay_models/content/content_statistics.py` |
| `analysis/behavior/content/dirichlet_multinomial.py` (removed: moved) | `analysis/replay_models/content/dirichlet_multinomial.py` |
| `analysis/behavior/content/estimator_comparison.py` (removed: moved) | `analysis/replay_models/content/estimator_comparison.py` |
| `analysis/behavior/content/fit_outputs.py` (removed: moved) | `analysis/replay_models/content/fit_outputs.py` |
| `analysis/behavior/content/model_checking.py` (removed: moved) | `analysis/replay_models/content/model_checking.py` |
| `analysis/behavior/content/model_comparison.py` (removed: moved) | `analysis/replay_models/content/model_comparison.py` |
| `analysis/behavior/content/session_fits.py` (removed: moved) | `analysis/replay_models/content/session_fits.py` |
| `analysis/behavior/content/simulation.py` (removed: moved) | `analysis/replay_models/content/simulation.py` |
| `analysis/behavior/content/uncertainty_content.py` (removed: moved) | `analysis/replay_models/content/uncertainty_content.py` |
| `analysis/behavior/content_response.py` (removed: moved) | `analysis/event_tables/content_response.py` |
| `analysis/behavior/contrast_aggregation.py` (removed: moved) | `analysis/replay_models/contrast_aggregation.py` |
| `analysis/behavior/coupling/__init__.py` (removed: moved) | `analysis/replay_models/coupling/__init__.py` |
| `analysis/behavior/coupling/swr_power.py` (removed: moved) | `analysis/replay_models/coupling/swr_power.py` |
| `analysis/behavior/covariate_timing.py` (removed: moved) | `analysis/replay_models/covariate_timing.py` |
| `analysis/behavior/fit_comparability.py` (removed: moved) | `analysis/replay_models/fit_comparability.py` |
| `analysis/behavior/fitting.py` (removed: moved) | `analysis/replay_models/fitting.py` |
| `analysis/behavior/model_specs.py` (removed: moved) | `analysis/replay_models/model_specs.py` |
| `analysis/behavior/per_bin_design.py` (removed: moved) | `analysis/replay_models/per_bin_design.py` |
| `analysis/behavior/rate/__init__.py` (removed: moved) | `analysis/replay_models/rate/__init__.py` |
| `analysis/behavior/rate/cross_history.py` (removed: moved) | `analysis/replay_models/rate/cross_history.py` |
| `analysis/behavior/rate/duration_aware_history.py` (removed: moved) | `analysis/replay_models/rate/duration_aware_history.py` |
| `analysis/behavior/rate/duration_history_simulation.py` (removed: moved) | `analysis/replay_models/rate/duration_history_simulation.py` |
| `analysis/behavior/rate/history_kernel_statistics.py` (removed: moved) | `analysis/replay_models/rate/history_kernel_statistics.py` |
| `analysis/behavior/rate/per_bin_rate_ladder.py` (removed: moved) | `analysis/replay_models/rate/per_bin_rate_ladder.py` |
| `analysis/behavior/rate/per_bin_rate_model.py` (removed: moved) | `analysis/replay_models/rate/per_bin_rate_model.py` |
| `analysis/behavior/rate/per_stop_rate_model.py` (removed: moved) | `analysis/replay_models/rate/per_stop_rate_model.py` |
| `analysis/behavior/rate/post_outcome.py` (removed: moved) | `analysis/replay_models/rate/post_outcome.py` |
| `analysis/behavior/rate/rate_fit_statistics.py` (removed: moved) | `analysis/replay_models/rate/rate_fit_statistics.py` |
| `analysis/behavior/rate/ridge_history_cv.py` (removed: moved) | `analysis/replay_models/rate/ridge_history_cv.py` |
| `analysis/behavior/rate/stop_statistics.py` (removed: moved) | `analysis/replay_models/rate/stop_statistics.py` |
| `analysis/behavior/rate/swr_contrast_rate.py` (removed: moved) | `analysis/replay_models/rate/swr_contrast_rate.py` |
| `analysis/behavior/rate/uncertainty_rate.py` (removed: moved) | `analysis/replay_models/rate/uncertainty_rate.py` |
| `analysis/behavior/tables/__init__.py` (removed: moved) | `analysis/event_tables/__init__.py` |
| `analysis/behavior/tables/_tables_common.py` (removed: moved) | `analysis/event_tables/_common.py` |
| `analysis/behavior/tables/bouts.py` (removed: moved) | `analysis/event_tables/bouts.py` |
| `analysis/behavior/tables/prepare_data.py` (removed: moved) | `analysis/event_tables/prepare_data.py` |
| `analysis/behavior/tables/summaries.py` (removed: moved) | `analysis/event_tables/summaries.py` |
| `analysis/behavior/tables/table_contracts.py` (removed: moved) | `analysis/event_tables/table_contracts.py` |
| `analysis/behavior/tables/tables_arm_patch.py` (removed: moved) | `analysis/event_tables/arm_patch_tables.py` |
| `analysis/behavior/tables/tables_event.py` (removed: moved) | `analysis/event_tables/event_table.py` |
| `analysis/behavior/tables/tables_stop.py` (removed: moved) | `analysis/event_tables/stop_table.py` |
| `analysis/behavior/tables/timebin_tables.py` (removed: moved) | `analysis/event_tables/timebin_tables.py` |
| `analysis/behavior/tables/trajectory.py` (removed: moved) | `analysis/event_tables/trajectory.py` |
| `analysis/behavior/tables/uncertainty.py` (removed: moved) | `analysis/event_tables/uncertainty.py` |

`analysis/behavior/_helpers.py` (removed: dissolved) was split by subject; each
function went to the lowest package that uses it:

| Function | New home |
|---|---|
| `single_arm_from_well`, `arms_of_wells`, `arm_to_patch`, `build_well_to_arm_map`, `stay_indicator_from_patches`, `stay_indicator` | `analysis/behavior/spatial_mapping.py` |
| `align_posterior_to_dot`, `safe_mode`, `first_row_floats`, `strict_mean`, `strict_sum`, `align_count_matrix`, `assert_event_label_alignment`, `assert_single_session_alignment` | `analysis/event_tables/_common.py` |
| `eq_indicator`, `eq_indicator_or_nan` | `analysis/behavior/covariates/candidate_arm.py` |
| `add_arm_fixed_effects` | `analysis/replay_models/model_specs.py` |

Two definitions moved down so that no package imports one after it:

- the per-event retrospective metrics (`compute_retrospective_metrics`, the five
  metrics and their `prev_arm` mirrors, `arm_path_well_to_well`), which the table
  build merges into the event table, from `analysis/replay_models/choice/retrospective.py`
  to `analysis/event_tables/retrospective_metrics.py`; the shuffle null stays;
- `raised_cosine_history_basis` and `reward_basis_from_lags`, which the reward-history
  covariates read, from `analysis/replay_models/per_bin_design.py` to
  `analysis/behavior/history_basis.py`.

## Scripts, 2026-11-13

The Part 3 runners moved from `scripts/behavior/` to `scripts/replay_models/`, beside
`analysis/replay_models/`; `scripts/behavior/` keeps `build_qvals_table.py` and
`fetch_spatial_bandit_behavior.sh` (removed 2026-12-06; in the git history before `6340da928`). The run names of `scripts/workflows/run_refits.py`
(`rate.per_bin.at_well`, `behavior.retrospective.all`, ...) did not change. Fit sidecars
written before the move record the old script path in `cli`.

| Old path | New path |
|---|---|
| `scripts/behavior/choice/run_retrospective_alignment.py` (removed: moved) | `scripts/replay_models/choice/run_retrospective_alignment.py` |
| `scripts/behavior/choice/run_stay_leave.py` (removed: moved) | `scripts/replay_models/choice/run_stay_leave.py` |
| `scripts/behavior/content/analyze_content_occupancy.py` (removed: moved) | `scripts/replay_models/content/analyze_content_occupancy.py` |
| `scripts/behavior/content/analyze_uncertainty_content.py` (removed: moved) | `scripts/replay_models/content/analyze_uncertainty_content.py` |
| `scripts/behavior/content/compare_content_estimators.py` (removed: moved) | `scripts/replay_models/content/compare_content_estimators.py` |
| `scripts/behavior/content/compare_event_source_models.py` (removed: moved) | `scripts/replay_models/content/compare_event_source_models.py` |
| `scripts/behavior/content/fit_replay_content_models.py` (removed: moved) | `scripts/replay_models/content/fit_replay_content_models.py` |
| `scripts/behavior/content/fit_swr_contrast_content.py` (removed: moved) | `scripts/replay_models/content/fit_swr_contrast_content.py` |
| `scripts/behavior/content/generate_replay_content_figures.py` (removed: moved) | `scripts/replay_models/content/generate_replay_content_figures.py` |
| `scripts/behavior/content/quantify_swr_overlap_geometry.py` (removed: moved) | `scripts/replay_models/content/quantify_swr_overlap_geometry.py` |
| `scripts/behavior/coupling/fit_swr_power_model.py` (removed: moved) | `scripts/replay_models/coupling/fit_swr_power_model.py` |
| `scripts/behavior/rate/fit_cross_history_rate.py` (removed: moved) | `scripts/replay_models/rate/fit_cross_history_rate.py` |
| `scripts/behavior/rate/fit_cross_history_ridge_cv.py` (removed: moved) | `scripts/replay_models/rate/fit_cross_history_ridge_cv.py` |
| `scripts/behavior/rate/fit_duration_aware_history_rate.py` (removed: moved) | `scripts/replay_models/rate/fit_duration_aware_history_rate.py` |
| `scripts/behavior/rate/fit_per_bin_rate_models.py` (removed: moved) | `scripts/replay_models/rate/fit_per_bin_rate_models.py` |
| `scripts/behavior/rate/fit_per_stop_rate_models.py` (removed: moved) | `scripts/replay_models/rate/fit_per_stop_rate_models.py` |
| `scripts/behavior/rate/fit_swr_contrast_rate.py` (removed: moved) | `scripts/replay_models/rate/fit_swr_contrast_rate.py` |
| `scripts/behavior/rate/fit_uncertainty_rate.py` (removed: moved) | `scripts/replay_models/rate/fit_uncertainty_rate.py` |
| `scripts/behavior/rate/plot_model_checking.py` (removed: moved) | `scripts/replay_models/rate/plot_model_checking.py` |
| `scripts/behavior/rate/plot_per_bin_rate_models.py` (removed: moved) | `scripts/replay_models/rate/plot_per_bin_rate_models.py` |
| `scripts/behavior/rate/plot_per_bin_rate_summary.py` (removed: moved) | `scripts/replay_models/rate/plot_per_bin_rate_summary.py` |
| `scripts/behavior/rate/plot_uncertainty_rate.py` (removed: moved) | `scripts/replay_models/rate/plot_uncertainty_rate.py` |

## Package modules, 2026-11-13 (second pass)

`analysis/hippocampus/` was dissolved into four packages, one per question, and two
packages were renamed: `analysis/events/` became `analysis/event_definition/` and
`analysis/inventory_comparison/` became `analysis/detector_comparison/`. The detectors
went to `detection/` (`data_aggregation.py`, which applies the paper's non-local event
rule to a decode, became `detection/nonlocal_events.py`), the decoder checks to
`decode_quality/`, the spike evidence to `event_evidence/` and the event statistics to
`event_properties/`; `decode_masks.py` joined `event_definition/`, and
`events/nonlocal_detection.py` became `event_definition/nonlocal_event_rule.py`.
`hippocampus/result_loading.py` was merged into the foundation `decoding/results.py`.
The `analysis.hippocampus` package no longer re-exports names (its PEP 562 table is
gone): import each name from the module that defines it. There are no compatibility
shims. Paths are under `src/continuum_swr_replay/`.

A pickle that holds an instance of a moved class names the class's old module. One
kind of stored file does: the memoryless detector's `*_memoryless_candidates.pkl`
(`CandidateSequences` and its config). Its reader,
`analysis/detection/memoryless_sequence/detect.py:load_candidates`, pointed the two
former module names at today's modules for the read until the memoryless rerun of
2026-11-14 (runs `e2331f976fd1-seed20260922` and its `-decoderencoding` control, written
under today's path), which the comparison and features runs now read; the shim was then
removed. The runs written before 2026-11-13 (`d0964cc76ed2-seed20260922` and older) keep
their candidate files under the former path, and nothing supported reads those files.

`nonlocal_probability` moved from `decoding/results.py` to
`analysis/event_definition/nonlocal_event_rule.py`, beside the new
`nonlocal_state_probability` (the same sum on the decoder's output), which the
non-local detector (`analysis/detection/nonlocal_events.py`) and five other callers
now use in place of an inline sum.

| Old module | New home |
|---|---|
| `analysis/events/__init__.py` (removed: moved) | `analysis/event_definition/__init__.py` |
| `analysis/events/analysed_time.py` (removed: moved) | `analysis/event_definition/analysed_time.py` |
| `analysis/events/artifact_intervals.py` (removed: moved) | `analysis/event_definition/artifact_intervals.py` |
| `analysis/events/artifact_masks.py` (removed: moved) | `analysis/event_definition/artifact_masks.py` |
| `analysis/events/classified_table.py` (removed: moved) | `analysis/event_definition/classified_table.py` |
| `analysis/events/cohort_selection.py` (removed: moved) | `analysis/event_definition/cohort_selection.py` |
| `analysis/events/eligibility.py` (removed: moved) | `analysis/event_definition/eligibility.py` |
| `analysis/events/epoch_normalizers.py` (removed: moved) | `analysis/event_definition/epoch_normalizers.py` |
| `analysis/events/gallery_sample.py` (removed: moved) | `analysis/event_definition/gallery_sample.py` |
| `analysis/events/immobility.py` (removed: moved) | `analysis/event_definition/immobility.py` |
| `analysis/events/nonlocal_detection.py` (removed: moved) | `analysis/event_definition/nonlocal_event_rule.py` |
| `analysis/events/swr_source.py` (removed: moved) | `analysis/event_definition/swr_source.py` |
| `analysis/hippocampus/__init__.py` (removed) | removed: its re-exports are gone; import from the defining module |
| `analysis/hippocampus/artifacts/__init__.py` (removed: moved) | `analysis/detection/artifacts/__init__.py` |
| `analysis/hippocampus/artifacts/detect.py` (removed: moved) | `analysis/detection/artifacts/detect.py` |
| `analysis/hippocampus/artifacts/features.py` (removed: moved) | `analysis/detection/artifacts/features.py` |
| `analysis/hippocampus/brain_state_reference.py` (removed: moved) | `analysis/event_properties/brain_state_reference.py` |
| `analysis/hippocampus/class_or_continuum.py` (removed: moved) | `analysis/event_properties/class_or_continuum.py` |
| `analysis/hippocampus/content_occupancy.py` (removed: moved) | `analysis/event_properties/content_occupancy.py` |
| `analysis/hippocampus/data_aggregation.py` (removed: moved) | `analysis/detection/nonlocal_events.py` |
| `analysis/hippocampus/decode_masks.py` (removed: moved) | `analysis/event_definition/decode_masks.py` |
| `analysis/hippocampus/detection_inputs.py` (removed: moved) | `analysis/detection/detection_inputs.py` |
| `analysis/hippocampus/event_analysis.py` (removed: moved) | `analysis/event_properties/event_analysis.py` |
| `analysis/hippocampus/event_statistics.py` (removed: moved) | `analysis/event_properties/event_statistics.py` |
| `analysis/hippocampus/gamma_power.py` (removed: moved) | `analysis/event_properties/gamma_power.py` |
| `analysis/hippocampus/hpc_raw_stats.py` (removed: moved) | `analysis/decode_quality/hpc_raw_stats.py` |
| `analysis/hippocampus/memoryless_sequence/__init__.py` (removed: moved) | `analysis/detection/memoryless_sequence/__init__.py` |
| `analysis/hippocampus/memoryless_sequence/comparison_simulation.py` (removed: moved) | `analysis/detection/memoryless_sequence/comparison_simulation.py` |
| `analysis/hippocampus/memoryless_sequence/config.py` (removed: moved) | `analysis/detection/memoryless_sequence/config.py` |
| `analysis/hippocampus/memoryless_sequence/detect.py` (removed: moved) | `analysis/detection/memoryless_sequence/detect.py` |
| `analysis/hippocampus/memoryless_sequence/epoch.py` (removed: moved) | `analysis/detection/memoryless_sequence/epoch.py` |
| `analysis/hippocampus/memoryless_sequence/event_table.py` (removed: moved) | `analysis/detection/memoryless_sequence/event_table.py` |
| `analysis/hippocampus/memoryless_sequence/likelihood.py` (removed: moved) | `analysis/detection/memoryless_sequence/likelihood.py` |
| `analysis/hippocampus/memoryless_sequence/recording_statistics.py` (removed: moved) | `analysis/detection/memoryless_sequence/recording_statistics.py` |
| `analysis/hippocampus/memoryless_sequence/scoring.py` (removed: moved) | `analysis/detection/memoryless_sequence/scoring.py` |
| `analysis/hippocampus/memoryless_sequence/shuffle.py` (removed: moved) | `analysis/detection/memoryless_sequence/shuffle.py` |
| `analysis/hippocampus/memoryless_sequence/simulation.py` (removed: moved) | `analysis/detection/memoryless_sequence/simulation.py` |
| `analysis/hippocampus/memoryless_sequence/sweep.py` (removed: moved) | `analysis/detection/memoryless_sequence/sweep.py` |
| `analysis/hippocampus/memoryless_sequence/sweep_controls.py` (removed: moved) | `analysis/detection/memoryless_sequence/sweep_controls.py` |
| `analysis/hippocampus/memoryless_sequence/sweep_replays.py` (removed: moved) | `analysis/detection/memoryless_sequence/sweep_replays.py` |
| `analysis/hippocampus/memoryless_sequence/sweep_statistics.py` (removed: moved) | `analysis/detection/memoryless_sequence/sweep_statistics.py` |
| `analysis/hippocampus/memoryless_sequence/sweep_summaries.py` (removed: moved) | `analysis/detection/memoryless_sequence/sweep_summaries.py` |
| `analysis/hippocampus/memoryless_sequence/window_statistics.py` (removed: moved) | `analysis/detection/memoryless_sequence/window_statistics.py` |
| `analysis/hippocampus/posterior_analysis.py` (removed: moved) | `analysis/decode_quality/posterior_analysis.py` |
| `analysis/hippocampus/property_contrast.py` (removed: moved) | `analysis/event_properties/property_contrast.py` |
| `analysis/hippocampus/quality_metrics.py` (removed: moved) | `analysis/decode_quality/quality_metrics.py` |
| `analysis/hippocampus/result_loading.py` (removed: moved) | `decoding/results.py` (`load_results`, `_load_saved_decode`) |
| `analysis/hippocampus/ripple_tetrodes.py` (removed: moved) | `analysis/detection/ripple_tetrodes.py` |
| `analysis/hippocampus/spike_evidence.py` (removed: moved) | `analysis/event_evidence/spike_evidence.py` |
| `analysis/hippocampus/start_and_rest_theta.py` (removed: moved) | `analysis/event_properties/start_and_rest_theta.py` |
| `analysis/hippocampus/state_evidence/__init__.py` (removed: moved) | `analysis/event_evidence/state_evidence/__init__.py` |
| `analysis/hippocampus/state_evidence/evidence.py` (removed: moved) | `analysis/event_evidence/state_evidence/evidence.py` |
| `analysis/hippocampus/state_evidence/io.py` (removed: moved) | `analysis/event_evidence/state_evidence/io.py` |
| `analysis/hippocampus/state_evidence/summary.py` (removed: moved) | `analysis/event_evidence/state_evidence/summary.py` |
| `analysis/hippocampus/state_evidence/terms.py` (removed: moved) | `analysis/event_evidence/state_evidence/terms.py` |
| `analysis/hippocampus/state_evidence/windows.py` (removed: moved) | `analysis/event_evidence/state_evidence/windows.py` |
| `analysis/hippocampus/swr_detectors.py` (removed: moved) | `analysis/detection/swr_detectors.py` |
| `analysis/hippocampus/triggered_analysis.py` (removed: moved) | `analysis/event_properties/triggered_analysis.py` |
| `analysis/inventory_comparison/__init__.py` (removed: moved) | `analysis/detector_comparison/__init__.py` |
| `analysis/inventory_comparison/adapters.py` (removed: moved) | `analysis/detector_comparison/adapters.py` |
| `analysis/inventory_comparison/availability.py` (removed: moved) | `analysis/detector_comparison/availability.py` |
| `analysis/inventory_comparison/cells.py` (removed: moved) | `analysis/detector_comparison/cells.py` |
| `analysis/inventory_comparison/components.py` (removed: moved) | `analysis/detector_comparison/components.py` |
| `analysis/inventory_comparison/epoch_comparison.py` (removed: moved) | `analysis/detector_comparison/epoch_comparison.py` |
| `analysis/inventory_comparison/evidence.py` (removed: moved) | `analysis/detector_comparison/evidence.py` |
| `analysis/inventory_comparison/example_windows.py` (removed: moved) | `analysis/detector_comparison/example_windows.py` |
| `analysis/inventory_comparison/feature_run.py` (removed: moved) | `analysis/detector_comparison/feature_run.py` |
| `analysis/inventory_comparison/features.py` (removed: moved) | `analysis/detector_comparison/features.py` |
| `analysis/inventory_comparison/heldout.py` (removed: moved) | `analysis/detector_comparison/heldout.py` |
| `analysis/inventory_comparison/heldout_sweep.py` (removed: moved) | `analysis/detector_comparison/heldout_sweep.py` |
| `analysis/inventory_comparison/inventory_run.py` (removed: moved) | `analysis/detector_comparison/inventory_run.py` |
| `analysis/inventory_comparison/kay_version.py` (removed: moved) | `analysis/detector_comparison/kay_version.py` |
| `analysis/inventory_comparison/nonlocal_comparison.py` (removed: moved) | `analysis/detector_comparison/nonlocal_comparison.py` |
| `analysis/inventory_comparison/overlap.py` (removed: moved) | `analysis/detector_comparison/overlap.py` |
| `analysis/inventory_comparison/pooling.py` (removed: moved) | `analysis/detector_comparison/pooling.py` |
| `analysis/inventory_comparison/populations.py` (removed: moved) | `analysis/detector_comparison/populations.py` |
| `analysis/inventory_comparison/recount.py` (removed: moved) | `analysis/detector_comparison/recount.py` |
| `analysis/inventory_comparison/schema.py` (removed: moved) | `analysis/detector_comparison/schema.py` |
| `analysis/inventory_comparison/selection.py` (removed: moved) | `analysis/detector_comparison/selection.py` |
| `analysis/inventory_comparison/swr_matrix.py` (removed: moved) | `analysis/detector_comparison/swr_matrix.py` |

## Scripts, 2026-11-13 (second pass)

`scripts/detection/` was split by the package each script drives. It keeps the
detector runners (`run_artifact_detection.py`, `run_swr_detection.py`,
`run_carey_detection.py`, `run_memoryless_detection.py`) and the memoryless sweeps
(`sweep_memoryless_detection.py`, `sweep_memoryless_controls.py`); the rest went to
`scripts/detector_comparison/`, `scripts/event_evidence/` and
`scripts/event_properties/`. Outputs written before the move record the old script path
in `produced_by`.

| Old path | New path |
|---|---|
| `scripts/detection/_report.py` (removed: moved) | `scripts/detector_comparison/_report.py` |
| `scripts/detection/add_state_shares.py` (removed: moved) | `scripts/detector_comparison/add_state_shares.py` |
| `scripts/detection/analyze_event_spike_evidence.py` (removed: moved) | `scripts/event_evidence/analyze_event_spike_evidence.py` |
| `scripts/detection/bootstrap_event_properties.py` (removed: moved) | `scripts/event_properties/bootstrap_event_properties.py` |
| `scripts/detection/measure_brain_state_reference.py` (removed: moved) | `scripts/event_properties/measure_brain_state_reference.py` |
| `scripts/detection/measure_event_gamma.py` (removed: moved) | `scripts/event_properties/measure_event_gamma.py` |
| `scripts/detection/measure_event_start_and_rest_theta.py` (removed: moved) | `scripts/event_properties/measure_event_start_and_rest_theta.py` |
| `scripts/detection/measure_ripple_class_structure.py` (removed: moved) | `scripts/event_properties/measure_ripple_class_structure.py` |
| `scripts/detection/report_event_features.py` (removed: moved) | `scripts/detector_comparison/report_event_features.py` |
| `scripts/detection/report_inventory_comparison.py` (removed: moved) | `scripts/detector_comparison/report_inventory_comparison.py` |
| `scripts/detection/run_event_features.py` (removed: moved) | `scripts/detector_comparison/run_event_features.py` |
| `scripts/detection/run_event_spike_evidence.sh` (removed: moved) | `scripts/event_evidence/run_event_spike_evidence.sh` |
| `scripts/detection/run_inventory_comparison.py` (removed: moved) | `scripts/detector_comparison/run_inventory_comparison.py` |
| `scripts/detection/run_state_evidence.py` (removed: moved) | `scripts/event_evidence/run_state_evidence.py` |
| `scripts/detection/split_state_evidence_by_swr.py` (removed: moved) | `scripts/event_evidence/split_state_evidence_by_swr.py` |
| `scripts/detection/sweep_memoryless_heldout.py` (removed: moved) | `scripts/detector_comparison/sweep_memoryless_heldout.py` |

## Decoding, 2026-11-14

Two moves into `decoding/`, neither changing behavior.

| Old place | New place |
|---|---|
| `scripts/decoding/_decode_runner.py`: `DecodeRunner`, `algorithm_params`, `create_detector`, `perform_decoding` | `decoding/fit.py` |
| `analysis/detection/memoryless_sequence/likelihood.py`: `CLUSTERLESS_LIKELIHOOD_KEYS`, `load_clusterless_encoding_model`, `clusterless_encoding_model`, `check_marks_match_encoding`, `interior_bin_distances_cm` | `decoding/encoding_model.py` |

`run_decode`, `organize_results`, `save_results_and_model` and `parse_decode_args` stay in
`scripts/decoding/_decode_runner.py`: they read `analysis.event_definition` (the HPC
decode's masks and SWR source) and `tables` (atomic writes), which `decoding/` may not
import. The memoryless detector's grid, windows and likelihood stay in its
`likelihood.py`.

## The memoryless comparison on Figure 1's run, 2026-11-16

The simulated comparison of the two replay detectors reads Figure 1's run and model. Its
values changed: every sweep was re-run.

| Old place | New place |
|---|---|
| `memoryless_sequence/sweep.py`: `build_recording`'s own recording (25 cells) and plain fit | `simulated_run.simulate_run` and `simulated_run.estimate_state_space_model` (30 cells, EM, the real decodes' settings) |
| `memoryless_sequence/sweep.py`: `non_local_intervals`; `recording_statistics.state_space_intervals` | `event_definition/nonlocal_event_rule.py`: `detect_nonlocal_events`; the labeled recording's dict carries `state_space_intervals` |
| `comparison_simulation`: `CONTINUOUS_OUTBOUND_EVENT`, `CONTINUOUS_INBOUND_EVENT`; reported values `recording_outbound_*`, `recording_inbound_*` | `SWEEP_EVENT` (the run has one sweep); `recording_sweep_*` |
| `scripts/figures/generate_figure01.py`: colors, sizes, the decoded-position panel, the row layout | `visualization/simulated_run_panels.py`, shared with `generate_memoryless_comparison.py` |
| `memoryless_sequence/simulation.py`: `stray_window_spikes`, `StrayWindowEvent`; `recording_statistics`: `stray_window_dispersions`, `outside_pieces`; reported values `recording_stray_window_*` | removed with the stray-window event of the labeled recording; the real-data pilot's outside-window values (`pilot_*`) remain |
| `generate_memoryless_comparison.py`: the burst, carving and held-out panels and `check_controls_claims`, `check_heldout_claims` | removed from the figure; the sweeps and their reported values remain |

## Figure 1's simulation, 2026-11-16

Figure 1's simulation and decode moved out of its script, and the non-local event rule became
one function. The comparison simulation's results are unchanged.

| Old place | New place |
|---|---|
| `scripts/figures/generate_figure01.py`: `make_example_detector`, the simulation and decode inside `generate_figure` | `analysis/detection/simulated_run.py` (`simulate_and_decode`, `DecodedSimulation`) |
| `analysis/detection/memoryless_sequence/comparison_simulation.py`: `DECODE_BIN_STRIDE`, `REMOTE_STATIONARY_CM`, `REMOTE_STATIONARY_S`, `splice_remote_stationary` | `analysis/detection/simulated_run.py`; `comparison_simulation` still exports them |
| `analysis/detection/nonlocal_events.py`: `get_confident_times` followed by `build_speed_eligible_event_cohort`, written out in the detector | `analysis/event_definition/nonlocal_event_rule.py`: `detect_nonlocal_events` |

| `scripts/decoding/run_decoding_bandit.py`: `nonlocal_detector_kwargs` | `decoding/transitions.py` |

Figure 1's recording also changed: the sweep that ends at the animal is in the first pause, and
a remote place held still is in the third (it was two sweeps). Its detector is now built from
the real decodes' settings (`nonlocal_detector_kwargs`, `NonLocalDecodingConfig`), where it had a
demo transition setting of its own.

## Simulated controls are events, not bursts, 2026-11-17

The two simulated controls of the memoryless comparison were called bursts; "event" in this
project already means what a detector reports, so the detectors' output on them is now a report.

| Old name | New name |
|---|---|
| `simulation.placeless_burst`, `simulation.jumping_burst`; conditions `"placeless_burst"`, `"jumping_burst"` | `placeless_event`, `jumping_event`; `"placeless_event"`, `"jumping_event"` |
| controls summary block `"bursts"` | `"control_events"` |
| `sweep_controls.BURST_DURATION_S` | `CONTROL_EVENT_DURATION_S` |
| `sweep_statistics.burst_share_range`, `placeless_burst_statistics` | `control_event_share_range`, `placeless_event_statistics` |

## A simulated event is when its spikes are, 2026-11-17

A simulated event's start and end were the bounds it was drawn in. A sparse event's first spike
can come well after its nominal start, and no detector can report what has not fired, so the
truth is now the span of the event's own spikes:

- Figure 1's run (`simulated_run.SimulatedRun.patterns`): each pattern from its first to its last
  spike, the silence from the last spike before it to the first after. The windows the patterns
  were drawn in are kept as `pattern_windows`; the training mask and the sweeps' placements still
  read those, so no fitted model or sweep recording changed.
- The comparison's recording (`comparison_simulation.simulate_and_decode`): the two added replays'
  rows of `event_times` are their spike spans (`simulation.added_spike_span`).
- The replay sweep: a report's onset and offset errors are against the replay's own first and
  last spike, computed where the report is scored (`sweep_replays.run_cell`); `duration_s` on a
  row is still the nominal duration of the grid. A pooled block (`timing_pooled`) gives the errors' quartiles,
  extremes and tail over the replays both detectors report.
- The replay sweep runs each combination up the track and down it (`sweep_replays.planned_cells`,
  `DIRECTIONS`; 9,912 cells). The animal rests at the top of the track wherever a replay is placed,
  so an upward replay ends at its edge nearest the animal and a downward one starts there; with
  upward replays alone the sliding window's long errors looked like a property of offsets.
- Each replay's placement and firing noise are drawn from generators seeded by the replay's own
  name (`sweep_replays.cell_key`, `SWEEP_SEED`), which also keys its shuffle. Before, the firing
  noise was seeded by the replicate's index alone, so the 9,912 replays shared 56 draws, and
  placements came from one generator in grid order. Every sweep value moved slightly.
- The sweep's cells run in parallel processes (`--n-workers`, 24 by default): most of a cell's time
  is JAX compiling the state-space decode for that cell's window. A row does not depend on the
  process count.

## The simulated comparison's code by experiment, 2026-11-17

| Old place | New place |
|---|---|
| `memoryless_sequence/sweep_statistics.py`: the controls' statistics (`controls_value`, `no_replay_statistics`, `control_event_share_range`, `parts_by_level`, `carving_statistics`, `part_recovery_statistics`) | `memoryless_sequence/controls_statistics.py` |
| `memoryless_sequence/sweep_statistics.py`: the held-out check's statistics (`pooled_heldout_rate`, `heldout_fold_statistics`, `placeless_event_statistics`, `lowest_estimator_agreement`, `heldout_event_classes`) | `detector_comparison/heldout_statistics.py` |
| `scripts/figures/generate_memoryless_comparison.py`, `paper/figures/memoryless_comparison/` | `scripts/figures/generate_supp_memoryless_comparison.py`, `paper/figures/supp_memoryless_comparison/` (tracked; Supplementary Figure S1 in `paper/main.tex`) |

Removed with the values that read them: `sweep_statistics.sweep_timing_statistics` and
`sweep_by_duration`, and the replay sweep summary's blocks `timing_by_duration`,
`median_duration_ratio_by_duration`, `by_path` and `median_by_distance_from_animal`. The pooled
timing block and the error distribution replace the first two; nothing read the last two.

The controls and the held-out check answer questions of their own in the question list (1.2 and
1.3); they were tagged to question 1.1 with the comparison figure's values.

## The replay sweep draws its replays, 2026-11-17

A swept replay's spikes were sampled at random from each cell's firing rate, so 280 of 9,912
replays had no spike at all and many had one or two. They are now drawn as Figure 1's patterns
are (`simulation.draw_replay`, `DrawnReplay`): spikes evenly spaced from the replay's start to
its end, at Figure 1's sweep's rate (`DRAWN_SPIKE_RATE_HZ`), each fired by the cell whose place
field the replay is passing. A replay's first and last spike are its start and end, and every
replay has at least five spikes. The sweep loses its firing-rate axis (`sweep.drawn_replay_grid`;
3,304 cells), and replicates differ only in where in the run the replay is placed. The four
replays added to the comparison's recording are drawn the same way. The controls and the
held-out check still sample their spikes (`sweep.replay_grid`, `inject_replay`).

## American spellings, 2026-11-19

Names took their American spellings (`scripts/checks/american_spelling.py` holds the word
list; `tests/repository/test_american_spelling.py` keeps the repository American). Every
module kept its place; one file was renamed. Paths are under `src/continuum_swr_replay/`.

| Old name | New name |
|---|---|
| `analysis/event_definition/analysed_time.py` (removed: renamed) | `analysis/event_definition/analyzed_time.py` |
| `analysed_time.analysed_bins`, `immobile_analysed_bins` | `analyzed_time.analyzed_bins`, `immobile_analyzed_bins` |
| `epoch_register.analysed_epochs`, `analysed_epoch_ids`, `analysed_decode_files`, `analysed_animals` | `analyzed_epochs`, `analyzed_epoch_ids`, `analyzed_decode_files`, `analyzed_animals` |
| `epoch_register.Status.ANALYSED`; the register's status `analysed` | `Status.ANALYZED`; `analyzed` |
| `runs.cli.select_analysed_epochs` | `select_analyzed_epochs` |
| `state_evidence.windows.analysed_regimes` | `analyzed_regimes` |
| `detector_comparison.features.neighbour_gaps` | `neighbor_gaps` |
| mpfc summary key `analysed_epochs` (macro `\MpfcAnalysedEpochs`) | `analyzed_epochs` (`\MpfcAnalyzedEpochs`) |
| `run_retrospective_alignment.py` provenance key `n_sessions_analysed` | `n_sessions_analyzed` |
| `compare_pfc_cohorts.py` columns `peak_penalised`, `median_abs_peak_penalised` | `peak_penalized`, `median_abs_peak_penalized` |
| `class_or_continuum.StepFit.n_labelled`: the `n_labelled` column of `ripple_class_structure/step_fits.csv` and `step_simulation.csv` | `n_labeled` (files written before keep `n_labelled`; nothing reads the column by name) |
| `run_memoryless_detection.py` left-out reason `NOT_ANALYSED` (`"not an analysed epoch in the epoch register"` in run manifests) | `NOT_ANALYZED` (`"not an analyzed epoch ..."`) |
| keyword arguments `state_evidence.windows.null_partners(centre_bins=)`, `pfc.modulation.prior_binds(penalised_peak=)` | `center_bins=`, `penalized_peak=` |

The PFC cohort records keep their key `n_analysed`: the records on disk carry it, and
`reported/mpfc/population.py` reads it.

## The all-bins cross-history model removed, 2026-11-20

The older cross-history runner, which fit `MODEL_CROSS_HISTORY_RATE` per session with every bin of a
stop at risk, was removed; nothing reported it. The rungs stay in `model_specs.py`: the duration-aware
model fits them as its onset-only comparison. Its stored output,
`models_per_bin_rate/cross_history_models.pkl`, is left on disk and nothing reads it. The module path is under
`src/continuum_swr_replay/`.

| Old path | New home |
|---|---|
| `analysis/replay_models/rate/cross_history.py` (removed: retired) | none |
| `scripts/replay_models/rate/fit_cross_history_rate.py` (removed: retired) | none |
| `tests/analysis/replay_models/rate/test_cross_history.py` (removed: retired) | none |

## The well visit in the tables, 2026-11-20

The well visit (first nose-poke in to final poke-out) became the tables' unit: the stop,
event and event × arm tables gained the visit columns (`docs/covariate_dictionary.md`,
"The well visit and its clocks"). What that replaced was removed. Paths are under
`src/continuum_swr_replay/` unless they start with `scripts/`.

| Removed | Replaced by |
|---|---|
| the dense stop time-bin table `stop_timebin_table.parquet` (canonical name `stop_timebin`, its row key in `tables/covariate_registry.py`) (removed: replaced by the visit bins) | the rate models' visit bins (`analysis/replay_models/visit_design.visit_timebins`), built per session from the stop and event tables; the file in `Processed-Data/replay_content/` is kept, no longer read |
| `analysis/event_tables/timebin_tables.build_stop_timebin_table`, `concat_session_timebin_tables`, `ONSETS_IN_EXCLUDED_BINS_ATTR` (removed: replaced by the visit bins) | `build_event_onset_table` stays; `scripts/tables/build_timebin_tables.py` writes only the event-onset table |
| `scripts/exploratory/_timeresolved_psth.py` (removed: its table is gone) | none |
| `scripts/tables/regenerate_stop_table.py` (removed: the tables are rebuilt as one set) | `scripts/tables/prepare_replay_content_data.py` |
| `scripts/tables/convert_tables_to_parquet.py` and the `fmt` parameter of `paths.table_path` (removed: the one-time pickle migration is done) | `table_path` names only the parquet file; the pickles stay under `_pickle_archive/` |
| `analysis.event_tables.uncertainty.nonlocal_weight_sum` (removed: re-export) | `analysis.event_tables.summaries.nonlocal_weight_sum` |
| `analysis.behavior.covariates.reward_basis_from_lags`, `analysis.behavior.covariates.history.reward_basis_from_lags` (removed: re-exports) | `analysis.behavior.history_basis.reward_basis_from_lags` |
| `analysis.replay_models.per_bin_design.arrival_spanning_stop_ids` (removed: moved) | `analysis.replay_models.visit_design.arrival_spanning_stop_ids`, beside the outcome-boundary shift and the bin coverage the two designs share |
| the rate and history constants re-exported by `analysis.replay_models.model_specs` (`RATE_BIN_S`, `TMAX`, `TMAX_ARRIVAL`, `N_HISTORY_LAGS`, `N_HISTORY_BASIS`, `N_REWARD_LAGS`, `REWARD_HISTORY_*`, `RECENCY_SPLINE_*`, `ARRIVAL_*`, `ARM_FE_PREDICTORS`, `SPLINE_KNOTS`, `N_CROSS_LONG_*`) (removed: re-exports) | `analysis.behavior.design_constants` |

## The supplementary figures named for their main figures, 2026-11-22

Each supplementary figure in the paper is the supplement of one main figure and is named for
it (`docs/development.md`, convention 11); its id in `reported/questions.py` is `SN`, a panel
`SNb`.

| Old place | New place |
|---|---|
| `scripts/figures/generate_supp_memoryless_comparison.py`, `paper/figures/supp_memoryless_comparison/`, figure id `memoryless_comparison` | `scripts/figures/generate_supp_figure01.py`, `paper/figures/supp_figure01/`, figure id `S1` (the supplement to Figure 1) |
| `scripts/figures/generate_supp_heldout_tetrode.py`, `paper/figures/supp_heldout_tetrode/`, figure id `heldout_tetrode` | `scripts/figures/generate_supp_figure02.py`, `paper/figures/supp_figure02/`, figure id `S2`, values tagged by panel `S2a` to `S2d` (the supplement to Figure 2) |
| `scripts/figures/generate_supp_event_gamma.py`, `paper/figures/supp_event_gamma/`, figure id `event_gamma` | `scripts/figures/generate_supp_figure03.py`, `paper/figures/supp_figure03/`, figure id `S3` (the supplement to Figure 3) |
| `tests/scripts/figures/test_generate_supp_memoryless_comparison.py`, `test_generate_supp_heldout_tetrode.py` | `test_generate_supp_figure01.py`, `test_generate_supp_figure02.py` |

## The per-time-bin counts by signal, 2026-11-22

The counts behind Figure 2i were extended to MUA, counted in the same pass and by
non-local probability, so that every count is a sum over one table.

| Old place | New place |
|---|---|
| `scripts/event_properties/measure_nonlocal_by_ripple_power.py`, `Processed-Data/nonlocal_by_ripple_power/` (`paths.NONLOCAL_BY_RIPPLE_POWER_DIR`) | `scripts/event_properties/measure_nonlocal_by_signal.py`, `Processed-Data/nonlocal_by_signal/` (`paths.NONLOCAL_BY_SIGNAL_DIR`): per epoch, signal (`ripple_power`, `mua`), signal bin and probability bin |
| `analysis.event_properties.class_or_continuum.rest_power_counts`, `nonlocal_share_by_power`, `RIPPLE_POWER_EDGES` | `analysis.event_properties.nonlocal_by_signal.rest_signal_counts`, `count_by_signal_and_probability`, `RIPPLE_POWER_EDGES` (with `MUA_EDGES`, `PROBABILITY_EDGES`, `nonlocal_counts`) |
| `analysis.event_properties.event_statistics.animal_power_counts` (columns `power_low`, `power_high`) | `event_statistics.animal_signal_counts` (columns `signal_low`, `signal_high`) |
| `draw_share_by_power` in `scripts/figures/generate_figure02.py` | `visualization.signal_share_panels.draw_share_by_signal`, which Figure 2's supplement draws MUA with |
| `reported.events.EventsInputs.nonlocal_by_ripple_power` | `EventsInputs.nonlocal_by_signal` |
| `scripts/exploratory/_trunk_zscore_timebin.py` (marked temporary) | removed |

## The declared-penalty check on the simulation engine, 2026-11-23

The declared-penalty check became a scenario list of the simulation engine
(`analysis/regression/simulation.py`), run by `scripts/checks/run_simulations.py`. Its
own drawing, fitting and reduction code was removed. In `scripts/checks/simulate_declared_penalty.py`:

| Old place | New place |
|---|---|
| `Session` (removed: replaced) | `cohort` returns each session's rows by key |
| `simulate` (removed: replaced) | `expected_counts` (the scenario's expected outcome); `regression.simulation.draw_data_set` draws |
| `fit_contrasts`, `summarize_data_set`, `run_data_set`, `run` (removed: replaced) | `regression.simulation.run` |
| `data_seed`, `bootstrap_seeds` (removed: replaced) | `regression.simulation.data_seed`, `regression.simulation.bootstrap_seeds` |
| `summarize` (removed: replaced) | `table`, from the engine's tables |
| `report` (removed: replaced) | the runner prints the table and its warnings (`run_simulations.warnings`) |
| `OUTPUT_NAME` (removed: replaced) | the runner writes `<model>.parquet` |

## The held-out tetrode run is one run, 2026-11-23

The stored held-out tetrode run in `Processed-Data/event_tetrode_holdout/` was replaced
on 2026-11-23 by the run that also holds the extra scores (the HPD length, the
shuffled-event reference, the rate and mark parts, the place information). That run was
made with the same settings and null seed 0, and until then it was in
`Processed-Data/event_tetrode_holdout_extra/`, a folder name that no longer exists. The
old run was deleted. The two runs had the same rows, and their shared columns differed by
run-to-run numerical noise of the GPU pass: the largest row difference in `gain` was
0.044 nats, and the cohort sum of `gain` differed by 0.76 nats in 5.65 million. The two
windows outputs that record the run's files, `Processed-Data/event_nonlocal_restriction_windows/`
and `Processed-Data/event_nonlocal_restriction_swr_allowed_windows/`, were made again.

| Old place | New place |
|---|---|
| `paths.EVENT_TETRODE_HOLDOUT_EXTRA_DIR` (removed) | `paths.EVENT_TETRODE_HOLDOUT_DIR` |
| `score_tetrode_holdout.py --extra-scores` (removed) | every run computes the extra scores; `--null-seed` stays |
| `tetrode_holdout.require_extra_columns`, `EXTRA_COLUMNS` (removed) | `tetrode_holdout.require_run_columns`, `RUN_COLUMNS` |
| `reported.events.require_trial_folds`, `require_tetrode_holdout_folds`, `read_tetrode_holdout` | `analysis.event_evidence.heldout_runs` |

## The restriction run is one run, 2026-11-24

The restriction run in `Processed-Data/event_nonlocal_restriction/` is, since 2026-11-24,
the run that scores all four decoders (local-only, SWR-only, full and SWR-allowed). It was
made with `score_nonlocal_restriction.py --from-stored-fit` from the fold-fit run of the
three decoders: each fold's decoder rebuilt from that run's records, no EM. Its header
records `settings.fit_source: stored` and `inputs.stored_fit`, the deleted run's folder name
and manifest digest, kept as the record of where the fit came from; every fold's fit facts
(transitions, initial distribution, convergence, the checks) are in this run's own records.
The run therefore cannot be resumed or gathered again under its own header; a decoder is
added later with `--from-stored-fit Processed-Data/event_nonlocal_restriction --output-dir
<new folder>`. The three-decoder run and its two derived outputs
(`event_nonlocal_restriction_heldout_events/`, `event_nonlocal_restriction_windows/`) were
deleted; the four-decoder run's derived outputs took their names
(they were `event_nonlocal_restriction_swr_allowed_heldout_events/` and
`event_nonlocal_restriction_swr_allowed_windows/`, folder names that no longer exist).

The three decoders' scores in this run differ from the deleted run's by about 3e-5 nats per
bin (each fold's `stored_score_difference`), which moves the full model's non-local
probability across 0.8 in a few bins: the held-out events are 88,370 instead of 88,373
(238 of 242 epochs have the same count). In the events summary 225 values moved, 16 by more
than 1e-4 relative, the largest by 1.9e-3 (an interval bound); no formatted value changed.
The 42 values `restriction_swr_allowed_run_*` and `restriction_heldout_swr_allowed_run_*`
(the second run's copies of three-decoder values and its held-out event counts) were
removed. `event_bin_facts`' records keep the deleted run's record digest
(`epoch_inputs.restriction_record`), which nothing checks.

| Old place | New place |
|---|---|
| `paths.EVENT_NONLOCAL_RESTRICTION_SWR_ALLOWED_DIR`, `..._SWR_ALLOWED_HELDOUT_EVENTS_DIR`, `..._SWR_ALLOWED_WINDOWS_DIR` (removed) | `paths.EVENT_NONLOCAL_RESTRICTION_DIR`, `..._HELDOUT_EVENTS_DIR`, `..._WINDOWS_DIR` |
| `EventsInputs.nonlocal_restriction_swr_allowed`, `nonlocal_restriction_swr_allowed_heldout_events` (removed) | `EventsInputs.nonlocal_restriction`, `nonlocal_restriction_heldout_events` |
| `REFUSED_FOUR` in `scripts/figures/generate_supp_figure02.py` (removed) | panel l reads panel i's runs |

## Figure 2's code, 2026-11-24

The figure scripts of Figure 2 and its supplement were given one shape (inputs read
first, then drawn), and what they share moved into shared modules. Paths are under
`src/continuum_swr_replay/` unless they start with `scripts/` or `tests/`.

| Old place | New place |
|---|---|
| `visualization/simulated_run_panels.py`: `LABEL_SIZE`, `SMALL_SIZE`, `PANEL_LETTER_SIZE`, `set_publication_style`, `MAX_FIGURE_SIZE_CM`, `TEXT_SIZE_LIMITS_PT`, `LINE_WIDTH_LIMITS_PT`, `check_journal_limits`, `drawn_extent`, `drawn_texts`, `TEXT_OVERLAP_PT`, `overlapping_texts`, `overlapping_panels`, `check_placement` (removed: moved) | `visualization/publication_style.py` |
| `tests/visualization/test_simulated_run_panels.py`: the journal-limit and placement tests (removed: moved) | `tests/visualization/test_publication_style.py` |
| `reported/events.py`: `EventsInputs`, `default_inputs`, `_input_staleness` (now `input_staleness`), `event_table_staleness`, `require_fold_fit`, `run_staleness`, `HeldoutRestriction`, `restriction_inputs_note`, `restriction_input_staleness`, `checked_reference`, `read_checked`, `HELDOUT_EVENTS_RERUN`, `HELDOUT_RESTRICTION_RERUN`, `heldout_restriction_refusal`, `read_heldout_restriction` (removed: moved; `reported.events.default_inputs` is the same function, for `summarize.py`) | `reported/inputs.py`, with `output_staleness`, `participation_staleness`, `read_figure_restriction` and `panel_refusal`, which the figures and the summary share |
| `scripts/figures/generate_figure02.py`: `generate_figure(nwb_file_name, epoch_name, data_dir, use_cache)` and `--data-dir` (removed) | `read_inputs(nwb_file_name, epoch_name, use_cache)`, then `generate_figure(inputs)`; the data root is `$CSR_PROCESSED_DATA_DIR` |
| `scripts/figures/generate_figure02.py`: `BOTTOM_LETTERS`, `BOTTOM_PANELS`, `BOTTOM_ROWS`, `BOTTOM_COLUMNS`, `read_participation(folder, ...)`, `restriction_refusal`; the panel names `traces`, `ripple_power` (removed) | `LAYOUT`, `PANELS`, `LETTERS`, `LETTER_ROWS`, `LETTER_COLUMNS`, `read_participation(inputs, ...)`, `reported.inputs.panel_refusal`; `event_traces`, `nonlocal_ripple_power` |
| `scripts/figures/generate_supp_figure02.py`: `read_inputs()`'s keys `calibration`, `no_spike`, `probability`, `distance`, `sweep`, `timing`, `mua`, `mua_states`, `split`, `outside`, `parts`; `REFUSED` (removed) | one key per panel, its name in `LAYOUT` (`nonlocal_mua` and `outside_distance` hold two tables each); `reported.inputs.panel_refusal` |
| `tests/scripts/figures/test_figure_script_fixes.py`: Figure 2's tests, its shared helpers and the `offline` fixture (removed: moved) | `tests/scripts/figures/test_generate_figure02.py`, `tests/support/_figure02_tables.py`, `tests/scripts/figures/conftest.py` |
| `test_the_figure02_panel_e_label_lies_inside_the_figure` (removed) | none: it drew a proxy of a layout the figure no longer has |
| `scripts/figures/generate_figure02.py`: `CLASS_ORDER`, `CLASS_COLORS`, `CLASS_LABELS`, `C_NO_SWR`, `DECODER_TIMES`, `DECODER_OUTSIDE`; `generate_supp_figure02.py`: `TRACE_CLASSES`, `TRACE_LABELS`, `OUTSIDE_LABEL`, `TRIGGER_WINDOW_S`; `generate_figure03.py` and `generate_supp_figure03.py`: `KINDS`; `visualization/figure_panels.py`: `_EVENT_CLASSES` (removed) | `visualization/palettes.py`: `EVENT_KINDS`, `OVERLAP_CLASSES`, `SIGNAL_LABELS`; `visualization/heldout_gain_panels.py`: `DIFFERENCE_LABELS`, `EVENTS_LABELS`; `analysis/event_properties/triggered_analysis.py`: `WINDOW_KINDS`, `TRIGGERED_WINDOW_S` |
| `scripts/figures/generate_figure02.py`: its render cache (`_compute_figure_inputs`, `_figure02_cache_path`, the four fingerprint functions, `FIGURE02_CACHE_VERSION`, `Processed-Data/intermediates/*_figure02_*_cache.joblib`), `--force-recompute` and `frame_event_counts` (removed) | `Processed-Data/event_trigger_windows/` (`scripts/event_properties/measure_trigger_windows.py`), read by `reported.inputs.read_trigger_windows`; `triggered_analysis.frame_event_counts`; the example session is loaded at each render (`read_session`) |
| `scripts/figures/generate_supp_figure02.py`: `read_frame_traces`, `_epoch_keys`, `_frame_epoch`, `--workers`, `NO_SPIKE_WORKERS`, `NO_SPIKE_SIGNAL` (removed) | `read_traces`, from `event_trigger_windows/` (`triggered_analysis.stored_no_spike_trace`, `stored_animal_window_medians`, `NO_SPIKE_SIGNAL`) |
| `scripts/figures/generate_figure02.py`: `EXAMPLE_NWB_FILE`, `EXAMPLE_EPOCH`; the example session read with `load_data` at each render (removed) | `parameters.EXAMPLE_NWB_FILE`, `EXAMPLE_EPOCH`; `Processed-Data/example_session/<epoch_id>/` (`scripts/decoding/store_example_session.py`), read by `reported.inputs.read_example_session`; the position, SWRs and track graph from the decode frame and the decode's environment |

## The per-animal shares by signal, 2026-11-24

The per-animal table by ripple power and MUA holds shares since the averaging rule
(each epoch's share, then the animal's mean over its epochs), so its functions were
renamed. `nonlocal_by_signal.nonlocal_counts` still returns per-epoch counts and keeps
its name.

| Old place | New place |
|---|---|
| `analysis.event_properties.event_statistics.animal_signal_counts` | `event_statistics.animal_signal_shares` |
| `analysis.event_properties.nonlocal_by_signal.animal_nonlocal_counts` | `nonlocal_by_signal.animal_nonlocal_shares` |
| `scripts/figures/generate_supp_figure02.py`: `read_mua_counts` | `read_mua_shares` |

## The regression fitter's test-only code, 2026-11-24

Public code of `analysis/regression/` that only the package's own tests used was removed
(the lead, 2026-11-24: "yes remove"), and the padded rows got one container. No result
changed: the stored reference outputs (`tests/analysis/regression/data/numpy_reference/`)
pass unedited. Paths are under `src/continuum_swr_replay/analysis/regression/`.

| Old place | Why it went, and what replaces it | Commit |
|---|---|---|
| `Likelihood.loglik`, `score_eta`, `information`, `dinformation`, `d2information` (removed) | only tests called them; the kernels call the families' `_jax_*` functions, which the tests now call through `tests/analysis/regression/conftest.py:family_kernel`; `weighted_design` stays | e6a115fd |
| `record.write_records`, `read_records`, `records_frame`, `JSON_FIELDS`, `describe` (removed) | only `test_record.py` used the parquet storage and the words of the causes; `FitRecord` and `NoFit` stay | 1bfcb448 |
| `support.terms_failing_share` (removed) | its 20 % rule was never applied by a fit; `constants.MAX_FAILING_SHARE` stays (the penalty search and `visit_rate.third_clock_decision` read it) | dcd7dbd4 |
| `terms.prior_sd_from_log_penalty` (removed) | only a test called it; the prior SD of a log penalty `rho` is `exp(-rho / 2)` | c82dd554 |
| `reml.PenaltySearch.n_grid_not_finite`, `share_without_fit` (removed) | only tests read them; `sum(search.grid_failures.values())`, and the share of `search.set_aside` not `fitted` | c82dd554 |
| `reml.SetAsideSession.running_away` (removed) | only tests read it; `reference.fit.running_away` | c82dd554 |
| `runtime.require_device` (removed) | a one-line wrapper; `in_float64` calls `runs.device.require_one_jax_device` | c82dd554 |
| `SetAsideSession(index, name, reference, refits, left_out, reason)` | `SetAsideSession(index, name, reference, refit)`, with `refits`, `left_out` and `reason` properties of the `SessionRefit` | 8debf964 |
| `likelihoods.Rows`, `likelihoods.Groups` (removed: moved) | `padding.Rows`, `padding.Groups` (`likelihoods` registers `Groups` as a JAX pytree) | afe5b9d8 |
| `padding.PaddedRows`, `padding.PaddedGroups` (removed) | `pad_rows` and `pad_groups` return `padding.Rows`: the offset, or the `Groups`, as its `aux` | afe5b9d8 |

## The pinned runs, 2026-11-24

The constants that pin which stored run of each analysis is the canonical one moved to
one block of `src/continuum_swr_replay/paths.py`, beside the roots they select, with one
naming, `<WHAT>_RUN`. No value changed. Code that a test patches reads a pin as
`paths.<PIN>` when called, so a test patches `paths`, not `swr_source`.

| Old place | New place |
|---|---|
| `analysis/event_definition/swr_source.py`: `SWR_INVENTORY_RUN_ID` | `paths.SWR_INVENTORY_RUN` |
| `analysis/event_definition/swr_source.py`: `ARTIFACT_INTERVALS_RUN_ID` | `paths.ARTIFACT_INTERVALS_RUN` |
| `analysis/detector_comparison/feature_run.py`: `EVENT_FEATURES_RUN` | `paths.EVENT_FEATURES_RUN` |
| `analysis/detector_comparison/feature_run.py`: `STATE_SPACE_FEATURES_RUN` | `paths.STATE_SPACE_FEATURES_RUN` |
| `paths.STATE_EVIDENCE_RUN` (among the folder names) | `paths.STATE_EVIDENCE_RUN` (in the pinned-run block) |
| `reported/detection.py`: `MEMORYLESS_PILOT_RUN` | `paths.MEMORYLESS_PILOT_RUN` |

## The events summary's builder is a package, 2026-11-24

`reported/events.py` (about 5,800 lines) was split into the package `reported/events/`,
organized as `reported/behavior/` and `reported/mpfc/` are: one module for each part of
the summary, a `common.py`, and an `__init__.py` with `summarize`, `TAGS` and
`default_inputs`. Every function, class and constant moved with its text unchanged; only
the imports changed. `summarize` now reads the event table and the visits and calls one
function per module, in the order the summary holds its values: the summary's keys,
values, tags and descriptions, and their order, are unchanged. Each part runs the lines
of the old `summarize` that made its values, unchanged; the names they read come from
`common.SummaryReads`. Paths are under `src/continuum_swr_replay/reported/`.

| Old place (`events.py`, removed: split) | New place |
|---|---|
| `summarize` | `events/__init__.py`: `summarize`, which calls `add_cohort`, `add_properties`, `add_signals`, `add_detectors`, `add_spike_evidence`, `add_content`, `add_tetrode_holdout`, `add_restriction`, `add_decoder`, `add_class_structure` and `add_validation`, one in each module below |
| `summarize`'s inner `stale`, `off_subset`, `off_visits`, `off_time_mask`, `add_counts` and the names it read once | `events/common.py`: `SummaryReads` (those five are its methods) |
| `TAGS`, `EVENTS_SUBSET`, `HELDOUT_EVENTS_SUBSET`, `CONTROL_SUBSET`, `CANONICAL_WINDOWS_SUBSET`, `TIME_SUBSET`, `DETECTOR_SUBSET`, `LEFT_OUT_SUBSET`, `SPIKE_EVIDENCE_SUBSET`, `BOUT_SUBSET`, `_RUN_GROUPS`, `_per_spike_interval`, `_interval_and_animals_positive`, `_animal_range_values`, `_share_interval`, `_epoch_files` | `events/common.py` (`TAGS` is also imported by `events/__init__.py`) |
| `event_cohort_values`, `visit_context_values`, `boundary_offset_values`, `boundary_timing_values` | `events/cohort.py` |
| `state_composition_values`, `_PROPERTIES`, `_PROPERTY_NAMES`, `property_values`, `start_distance_values`, `_class_median_values`, `hpd_tight_values`, `_DISTANCE_BANDS`, `content_distance_values`, `property_interval_values`, `rest_theta_values`, `with_start_and_rest_theta`, `_SPEED_PROPERTIES`, `speed_values` | `events/properties.py` |
| `_SIGNAL_EVENT_COLUMNS`, `_SIGNAL_LABELS`, `brain_state_values`, `gamma_z_values`, `_signal_values`, `gamma_db_values`, `with_brain_state`, `gamma_triggered_curves` | `events/signals.py` |
| `DETECTORS`, `MAIN_DETECTOR`, `detector_visit_values`, `other_detector_values`, `TEXT_FOUND_DETECTORS`, `nonlocal_found_values`, `detections_with_nonlocal_values`, `left_out_values` | `events/detectors.py` |
| `_SPIKE_EVIDENCE_GROUPS`, `spike_evidence_metrics`, `spike_evidence_values`, `spike_evidence_visit_values`, `heldout_by_swr_values`, `heldout_bout_values` | `events/spike_evidence.py` |
| `content_occupancy_values`, `_MASS_PLACE`, `_content_mass_rows`, `_mass_by_place`, `_mass_by_event`, `_mass_by_patch`, `content_mass_along_arms`, `content_mass_tables`, `with_event_start_end`, `content_along_arms_bins` | `events/content.py` |
| `participation_values`, `likelihood_advantage_values`, `tetrode_holdout_values`, `shared_content_values`, `tetrode_holdout_extra_values`, `low_rate_values`, `resolved_content_values` and their constants (`_TETRODE_HELD_OUT`, `_CONTROL_AGREEMENT`, `_WIDTH_BINS`, `_WIDTH_WORDS`, `_REFERENCE_WORDS`, `_UNMATCHED_DONOR`, `_MATCHED_DONOR`, `_HELDOUT_MEASURES`, `_TENTHS`, `_PLACES`, `_PLACE_RATE_WORDS`) | `events/tetrode_holdout.py`, with `ParticipationReads`, what the restriction values read of the participation run |
| `window_run_note_staleness`, `WindowValues`, `OutsideSwrValues`, the eight `restriction_*_values` and their constants (`_RESTRICTION_*`, `_OUTSIDE_SWR_*`, `_INSIDE_SWR_BINS`, `_EPOCH_REDUCTION`, `_GROUP_WORDS`, `_FULL_MINUS_SWR`, `_full_minus_swr_values`, `_CONTRAST_TIME_BINS`, `_SWR_ALLOWED_RUN`) | `events/restriction.py` |
| `CALIBRATION_BINS`, `_STATE_WORDS`, `decoding_error_values`, `calibration_values`, `_state_fraction_values`, `state_fraction_values`, `immobile_state_fraction_values` | `events/decoder.py` |
| `spike_evidence_staleness`, `OTHER_STEP_PROPERTIES`, `STEP_KNOTS`, `STEP_WINDOW_Z`, `class_distribution_values`, `nonlocal_power_values`, `_STATE_SIGNALS`, `_STATE_MEASURES`, `state_by_signal_values`, `nonlocal_mua_values`, `_step_statistics`, `class_step_values`, `class_step_evidence_values`, `class_step_values_with_staleness` | `events/class_structure.py` |
| `nonlocal_probability_values`, `_SWEEP_SETTINGS`, `rule_sweep_values`, `_CALIBRATED_STATES`, `_CALIBRATION_CAVEATS`, `state_calibration_values` | `events/validation.py` |

## The unit of the fit, 2026-11-24

`fit_sessions` fits one model for each unit of the fit (a session, a day or an animal:
`fit_by`), with a baseline for each session of a unit. At `fit_by="session"` every record is
the one of before, with two new fields (`fit_by`, `sessions`). Paths are under
`src/continuum_swr_replay/analysis/regression/`.

| Old place | New place | Commit |
|---|---|---|
| `sessions._fit_session` (renamed) | `sessions._fit_unit`: one fit of a unit of the fit (a session, a day or an animal; `fit_sessions(..., fit_by=...)`) | fa7a43ac |
| `sessions.SessionKey` (moved) | `tables.session_keys.SessionKey`; `terms` and `sessions` import it, so `from ...regression.sessions import SessionKey` still works | fa7a43ac, 47942202 |
| `shared_statistics.unit_summary` (moved) | `units.unit_summary`, beside `units.unit_values` and `units.unit_estimate`; `shared_statistics` keeps `estimand_summary` and `animal_mean_interval` | d109c0ac |
| `shared_statistics._UNIT_KEY_LEVELS`, `tests/analysis/test_unit_key_levels.py` (removed) | `tables.session_keys.FIT_BY_COLUMNS`, read through `fit_by_columns` | d109c0ac |
| `simulation._unit_c` (moved) | `terms.Design.contrast_on` (a contrast mapped onto a fit's coefficients by name; it refuses one that reads a baseline) and `terms.Design.baseline_read`, which the engine's `Model` now calls to refuse an estimand on a baseline | 6e95bb1e |
| `collinearity.concurvity(..., intercept=<int>)`, `term_collinearity(..., intercept=<int>)` | `intercept=<list of columns>` (the intercept's column among them) or `None`; an int is no longer taken | 1b01e198 |
| `simulation._unit_key`, `simulation._unit_values`, `simulation._reduced_estimate` (removed) | `FitRecord.unit_key`, `units.unit_values`, `units.unit_estimate` | d109c0ac |

## The rate branch takes master, 2026-11-26

The branch `visit-rate-validation` merged master (908f05af) in 45565605. Its per-animal check of the
rate model's reward coefficient and the target computed for it are removed: a fit at
`fit_by="animal"` (with the shared curves of design C) and the engine's unit target `planted_unit`
replace them. The engine's own fit and the joint run of both kinds were then removed too
(2026-11-26): `regression/simulation.py` and its tests are master's. Neither is merged to master; both
are reachable at the tag `rate-validation-with-joint-run-ae44dce8`, and the code of the earlier
reports at `rate-validation-frozen-5d97fd98`. Paths are under `src/continuum_swr_replay/analysis/`.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/rate/visit_rate.REWARD_LEVELS`, `VisitRateSettings.reward_level`, `AnimalReward`, `AnimalRewardFit`, `ANIMAL_REWARD_MAX_ITER`, `ANIMAL_REWARD_MAX_STEP`, `ANIMAL_REWARD_TOL`, `_profile_terms`, `_fit_animal`, `fit_animal_rewards`, `_check_provisional`, `_fit_records` (removed) | `regression.sessions.fit_sessions(..., fit_by="animal")`, a baseline for each session (`terms.build_design(..., baseline=)`) | bbc13322 |
| `replay_models/rate/visit_rate_statistics.animal_reward_values`, `summarize_animal_rewards` (removed) | `regression.units.unit_summary` at `fit_by="animal"` | bbc13322 |
| `replay_models/rate/visit_rate_simulation.animal_level_fit`, the `"animal"` model of `_models`, `Config.animal_level`, the table's `level` column (removed) | a model at `fit_by="animal"` in the engine | bbc13322 |
| `tests/analysis/replay_models/rate/test_visit_rate_animal_reward.py` (removed) | `tests/analysis/regression/test_sessions.py`, `test_units.py` (the fit and the reduction at the animal unit) | bbc13322 |
| `replay_models/rate/visit_rate_scenarios.shared_ratio_projection` (removed) | `regression.simulation`'s unit target `planted_unit` | 6d05d866 |
| `replay_models/rate/visit_rate_simulation._animal_truth`, the scenarios' `"animal"` truths, the table's `truth_animal`, the reference rate of `_scenario_truth` and `_zero` (removed) | `planted_unit` | 6d05d866 |
| `regression/simulation._animal_data_set_row`, the animal units of `_own_units`, `_planted_beta(..., absent_allowed)`, the own-fit exemption and the inside-coefficient guard of `_check`, the animal-unit `reject_day` of `summarize` (removed) | `fit_by="animal"` and `units.unit_summary`; master's `_planted_beta` and `_check` | 67763447 |
| `regression/simulation._data_set_row` (split into `_data_set_row` and `_reduced_row`) | undone: master's `_data_set_row` | 67763447, 0f33f726 |
| `replay_models/rate/visit_rate_simulation.joint_fit`, `joint_simulation`, `JointConfig`, `JOINT_QUICK`, `_kind_units`, `_KindRows`, `_joint_truths`, `joint_table`, `joint_estimand`, `KIND_COLUMN`, `DIFFERENCE`, `JOINT_ESTIMANDS`, `JOINT_SCENARIOS`, `JOINT_PRIOR_SDS`, the `kind="both"` dispatch, and their tests (removed) | not merged to master; reachable at the tag `rate-validation-with-joint-run-ae44dce8`. The kind difference at a day or an animal is to be an extension of master's engine | 61188272 |
| `regression/simulation.Model.fit`, `fit_estimands`, `fit_columns`, `estimand_names`, `OwnFit`, `UNIT_COLUMNS`, `_own_units`, `_own_fit_rows`, and the own-fit tests of `tests/analysis/regression/test_simulation_engine.py` (removed) | not merged to master; reachable at the tag `rate-validation-with-joint-run-ae44dce8`. Master's engine at `fit_by` | 0f33f726 |
| `replay_models/rate/visit_rate_simulation.PRIOR_SDS` `(1, 2, 4, 8)` | `(visit_rate.WEAK_PRIOR_SD, *visit_rate.WEAK_PRIOR_SD_SENSITIVITY)`, that is (2, 1, 4) | 817fa1b4 |
| `shared_statistics.animal_mean_interval` (the branch's copy) | master's `shared_statistics.animal_mean_interval` (the same arithmetic, with an `sd` key) | 45565605 |

## The rate model's reward effect, an arrival curve for each outcome, 2026-11-26

The convention's twenty-sixth round decided the form of the rate model's reward effect: an arrival
curve for each last outcome, read over declared windows. The form of a shared arrival curve plus a
difference curve, `reward_form="time_varying"`, was decided against and is removed. Paths are under
`src/continuum_swr_replay/analysis/replay_models/`.

| Old place | New place | Commit |
|---|---|---|
| `rate/visit_rate.REWARD_FORMS` value `"time_varying"` and its branch of `model_terms` and `tested_terms` (removed) | `REWARD_FORMS` value `"by_outcome"`, the default: `OMITTED_ARRIVAL_TERM`, `REWARDED_ARRIVAL_TERM` (now the by-outcome form's curve after a reward), `ARRIVAL_BY_OUTCOME`, each curve at its own penalty | d464e255 |
| `declared_tests` Q2 as `CoefficientContrast(plus=("last_outcome_rewarded",))` | Q2 as `OutcomeWindowContrast` over `Q2_WINDOW_S` (4 to 10 s); the new `Q2-onset` over `ONSET_WINDOW_S` (2 to 4 s); Q1 reads `s(time_since_visit_start_s):last_outcome_rewarded=0` | d464e255 |
| the coefficient form's Q1, Q2 and Q7a (`visit_rate.declared_contrasts` of `reward_form="coefficient"`) | the coefficient form gives `visit_rate.SECONDARY_ESTIMAND` (`"reward_coefficient"`) only | d464e255 |
| `rate/visit_rate_scenarios.Planted.omission_side` (Q2: the mean of the effect over the rewarded rows), `TRUTH_OF_FORM["time_varying"]` (removed) | `Planted.by_outcome` (Q1, Q7a, and Q2 and Q2-onset as the means of the effect over the windows, `window_means`, `WINDOWS`); `TRUTH_OF_FORM["by_outcome"]` | d464e255 |
| `Planted.pooled`'s Q1, Q2 and Q7a | `Planted.pooled` holds the reward coefficient's projection alone, keyed `SECONDARY_ESTIMAND` | d464e255 |
| the identification of model D's lag curve per session inside `rate/visit_rate.model_d_rows`, and its counts in `CohortRows.counts` | `visit_rate.lag_curve_counts`, judged on the rows of the unit of the fit at `fit_visit_rate`; the counts are in each record's `cohort_counts` | 7b1811db |
| `rate/visit_rate._session_rows` | `visit_rate._unit_rows` (the sessions' rows and each unit's counts) | 7b1811db |
| `rate/visit_rate_simulation` table columns `truth_session`, `truth_omission_side` | `truth_by_outcome`, `truth_pooled` | d464e255 |

## The rate model's third clock removed, 2026-11-26

The lead (2026-11-26, 19:15): "no just two". The rate model has two clocks. Paths are under
`src/continuum_swr_replay/analysis/replay_models/rate/`. The time-bin table keeps `time_until_stretch_end_s`
(`replay_models/visit_design.py`); no model reads it.

| Old place | New place | Commit |
|---|---|---|
| `visit_rate.STRETCH`, `CLOCK_BASES[STRETCH]`, the stretch entries of `CLOCK_LOG_PENALTIES` (removed) | none: `VisitRateSettings.clocks()` is `(ARRIVAL, LEAVING)` | e680cffd |
| `visit_rate.VisitRateSettings.include_stretch_clock` (removed) | none | e680cffd |
| `visit_rate.third_clock_decision`, `ThirdClockDecision` (removed) | none | e680cffd |
| `visit_rate_statistics.third_clock_q7a`, `ThirdClockQ7a` (removed) | none | e680cffd |
| `visit_rate_scenarios.PlantedClocks.stretch` (removed) | none | e680cffd |
| `visit_rate_scenarios.drop_before_small_movements` (removed in e680cffd) | restored, with `STRETCH_COLUMN` (the time-bin column it plants on; no model reads it) | a2982704 |
| the stretch targets of `CLOCK_TARGETS` (removed) | none | e680cffd |
| `visit_rate_simulation` scenario `"drop_before_small_movements"` and the stretch column of `synthetic_visit_rows` (removed in e680cffd) | restored, last in both kinds' lists | a2982704 |
| `tests/analysis/replay_models/rate/test_visit_rate.py::test_third_clock_rule`, `::test_third_clock_rule_at_its_boundary`, `::test_third_clock_rule_counts_units`; `test_visit_rate_statistics.py::test_q7a_with_and_without_the_third_clock`; `test_visit_rate_scenarios.py::test_a_stretch_curve_enters_the_rate` (removed) | none | e680cffd |

## The rate model's declared windows removed, 2026-11-29

The lead (2026-11-29, 02:56): "I don't think we have to be arbitrarily setting windows here. We can
describe the effect and the variability." The record is the thirty-first round of
`docs/design/2026-11-20-regression-convention-and-figure04.md` (removed 2026-12-06; in the git history before `38f03a702`). Paths are under
`src/continuum_swr_replay/analysis/` unless a path says otherwise.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/declared_tests` estimands Q1, Q2, Q2-onset and Q7a, `OutcomeWindowContrast`, `Q2_WINDOW_S`, `ONSET_WINDOW_S` (removed) | none: the rate model has no declared test; its reward effect is the difference curve, `replay_models/rate/visit_rate.difference_curve_rows`, with its band | 03f1013c |
| `replay_models/rate/visit_rate.RATE_ESTIMANDS`, `WINDOW_TESTS`, `WINDOW_TEST_UNIT`, `is_declared_test` (removed) | none | 03f1013c |
| `visit_rate.window_contrast`, `window_reads`, `window_parts`, `window_support`, `WINDOW_SUPPORT`, `SUPPORT_PART_S` (removed) | `visit_rate.axis_counts` (`AXIS_COUNTS` in each record's `cohort_counts`) and `visit_rate_statistics.axis_count_table`: the visits and at-risk seconds of each last outcome at each point of each curve's axis | 03f1013c |
| `visit_rate.ARRIVAL_CENTER_S` and the arrival curves' `center_on` (removed) | each arrival curve sums to zero over its outcome's pooled rows | 03f1013c |
| `visit_rate.TIME_RANGE_CAPS_S`, `VisitRateSettings.max_time_since_arrival_s`, the cohort counts `bins_`/`events_beyond_time_range`, `..._beyond_time_range_before_leaving`, `visits_beyond_time_range_before_leaving` (removed) | none: no time cap | 03f1013c |
| `visit_rate.Q1_REFERENCE_WINDOWS`, `VisitRateSettings.q1_reference_s` (removed) | none | 03f1013c |
| `visit_rate.difference_grid`, `DIFFERENCE_STEP_S` | `visit_rate.clock_grid`, `CLOCK_GRID_STEP_S` (the grid of either clock) | 03f1013c |
| `visit_rate.declared_contrasts` of the by-outcome form | refused (no scalar value); the coefficient form's reward coefficient (`SECONDARY_ESTIMAND`) stays | 03f1013c |
| `rate/visit_rate_statistics.summarize_estimands(..., min_visits=)`, `_passes`, the summary columns `min_visits`, `n_units_below_min_visits`, the unit table's `visits_omitted`, `visits_rewarded`, `at_risk_s_omitted`, `at_risk_s_rewarded` (removed) | every finite value enters the summary; `n_units_without_value` stays | 03f1013c |
| `rate/visit_rate_scenarios.Planted.by_outcome`, `Planted.for_form`, `TRUTH_OF_FORM`, `WINDOWS`, `window_means`, `PlantedClocks.curve_values`, the `q1_reference_s` argument of every scenario (removed) | `Planted.pooled`, the reward coefficient's truth | 03f1013c |
| `rate/visit_rate_simulation.estimand_support`, the by-outcome run, the table columns `truth_by_outcome`, `truth_pooled`, `declared_test` (removed) | the coefficient form's run only (`Config.reward_form="coefficient"`); a run of the by-outcome form is refused | 03f1013c |
| `regression/simulation.Model.support`, the `sessions` column `below_support`, the summary column `share_below_support`, and the warning of `scripts/checks/run_simulations.py` on it (removed) | none | ccd60c0a |
| `regression/terms.Smooth.center_on` (removed) | none: a smooth sums to zero over its pooled rows (of its level) | cb58dabd |

## The rate series' layers in one place, 2026-11-29

The lead (2026-11-29): the series of models in three layers, the outcome of this visit, log time as the
default and the stiffness chosen by REML (D12, D13, D18, D21, D25, D26). The record is the thirty-second
round of `docs/design/2026-11-20-regression-convention-and-figure04.md`. Paths are under
`src/continuum_swr_replay/analysis/` unless a path says otherwise. Commit: the branch
`rate-series-layers` (b7c6cab8).

| Old place | New place | Commit |
|---|---|---|
| `replay_models/rate/visit_rate.MODELS` ("A", "D"), `MODEL_NAMES`, `REWARD_FORMS`, `VisitRateSettings.reward_form` (removed) | `visit_rate.MODELS`, the table of the series (B0 to B6, the questions' models, the joint model), and `visit_rate.model_terms(model, settings)`; mirrored in `docs/rate_series.md` | b7c6cab8 |
| `visit_rate.REWARD` = `last_outcome_rewarded`, the last known outcome | `visit_rate.REWARD` = `reward_this_visit`, this visit's outcome from its pump onset (`visit_rate.outcome_columns`) | b7c6cab8 |
| model D's lags, the bins' `known_reward_outcome_lag_1..10`, and `visit_rate.model_d_rows`, `lag_curve_counts` (removed) | `visit_rate.PAST_OUTCOME_COLUMNS`, the ten visits before; the rows of a model are `visit_rate.model_rows`; the lag curve's identification is checked on each unit's rows | b7c6cab8 |
| `visit_rate.OMITTED_ARRIVAL_TERM`, `REWARDED_ARRIVAL_TERM`, `ARRIVAL_BY_OUTCOME`, `difference_curve_rows` (removed) | `visit_rate.ARRIVAL_TERM`, `REWARD_EFFECT_TERM`, `reward_effect_rows` (the coefficient of `rew` plus the reward-effect curve) | b7c6cab8 |
| `visit_rate.CLOCK_LOG_PENALTIES`, `CLOCK_LOG_PENALTIES_ARE_PROVISIONAL`, `CLOCK_PENALTY_SETTINGS`, `PROVISIONAL_USES`, `CalibratedPenalty`, `calibrate_log_penalty`, `VisitRateSettings.clock_penalty`, `log_penalties`, `calibrated_penalties`, `fit_visit_rate(..., allow_provisional=)` (removed) | every curve's penalty chosen by REML in each unit's fit (`regression/sessions.fit_sessions(..., reml_terms=)`); a penalty from another fit is `VisitRateSettings.held_log_penalties` | b7c6cab8 |
| `visit_rate.declared_contrasts`, `SECONDARY_ESTIMAND`, `require_declared_penalized`, `tested_terms`, `fit_visit_rate_session` (removed) | the coefficient of `rew`, `visit_rate_statistics.REWARD_ESTIMAND`; `support.require_tested_penalized` called by `build_visit_rate_design`; `fit_visit_rate` of one session | b7c6cab8 |
| `VisitRateFit.design`, one design on the pooled rows of the run | `VisitRateFit.designs`, one per unit, built on the unit's own rows | b7c6cab8 |
| the clocks on plain time (`CLOCK_BASES` knots 0.5 s and 0.1 s apart) | the log axis `log(t + c)`, `VisitRateSettings.axis_constant_s` (0.1 s; 0.05 and 0.25 s beside it) | b7c6cab8 |
| `rate/visit_rate_statistics.difference_curves`, `difference_curve_band` (removed) | `reward_effect_curves`, `reward_effect_band` | b7c6cab8 |
| `rate/visit_rate_scenarios.later_onset_after_omission`, `drop_before_leaving`, `drop_before_small_movements`, `STRETCH_COLUMN`, `LEAVING_CELL_S`, `poisson_projection(..., by_outcome=)`, `Projection.leaving`, `arrival_at`, `leaving_at` (removed) | none: the simulation list fits B2, which has no leaving curve and one value; the projection is onto B2's form | b7c6cab8 |
| `rate/visit_rate_simulation.CLOCK_TARGETS`, `CALIBRATION_SEED`, `calibrate_clocks`, `Config.reward_form`, `Config.calibrate`, `Config.calibration_path`, the run attributes `calibration` and `allow_provisional`, the table columns `reward_form` and `calibrate`, the scenarios `later_onset`, `drop_before_leaving`, `drop_before_small_movements` (removed) | the list fits B2 (`visit_rate_simulation.MODEL`), REML in each unit; the table column `series_model` | b7c6cab8 |
| `replay_models/declared_tests.BASELINES` entries `visit_rate_A`, `visit_rate_D` (removed) | `visit_rate.BASELINE` | b7c6cab8 |

### The review's fixes of the layers, 2026-11-29

The lead: "Animal stiffness" (14:47) and "Keep" (15:07); the record is the thirty-second round.

| Old place | New place | Commit |
|---|---|---|
| `visit_rate.CLOCK_GRID_STEP_S`, `clock_grid(clock)` (0.1 s steps from 0) | `visit_rate.clock_cells(clock, settings)`, `clock_grid(clock, settings)`: points even on the log axis, each the middle of its count cell | this branch |
| `visit_rate.PENALTY_RULE` | `visit_rate.PENALTY_RULES`: REML at the animal, held from the animal's fit at a day or a session | this branch |
| `visit_rate._centering_rows`, `model_settings["centered_on"]` (removed) | a unit with no row of `rew` 1 leaves out the reward-effect curve (`model_settings["terms_left_out"]`) | this branch |
| the drop of bins without ten known past outcomes; the 0/1 and NaN past outcomes | +1/2, -1/2 and 0 (unknown), no bin dropped | this branch |
| the counts' outcomes `not_rewarded`, `rewarded` on a time axis | `visit_rate.STATES` (omission, rewarded before the pump, after it) | this branch |
| `visit_rate_scenarios.ARRIVAL_CELL_S`, `poisson_projection(..., arrival_cell_s=)` | `ARRIVAL_CELLS`, `arrival_cell_edges`, cells even on the log axis | this branch |
| `visit_rate_simulation.smoothed_log_rate(..., spacing_s, ...)` on plain time | `smoothed_log_rate(..., n_basis, log_penalty, axis_constant_s)` on the log axis | this branch |

## The old rate models retired, 2026-11-29

The lead (2026-11-29, 11:10 PST): "I want to retire the old code". The old models
of the rate of non-local events were removed: the per-stop family (Family A), the
per-bin ladder (Family B), the history models, the SWR-contrast rate ladders and
the uncertainty rate model. A series of models on the visit rate model
(`replay_models/rate/visit_rate.py`), one step for each question, is planned to
replace them; "planned" in the tables below marks a replacement not built yet.

The lead's answers to the list of old analyses with no replacement (2026-11-29,
11:59 PST): "1. Retire 2. Retire 3. Let's consider if anything is worth asking 4.
Let's consider if anything is worth asking 5. This is an interesting comparison 6.
Ok", where 1 is the rates outside the well visits, 2 the clock "time since the
animal became still", 3 the old task variables, 4 the old forms of value and
uncertainty, 5 the rate of the events of the SWR detector and the MUA detector,
and 6 keeping the dwell values. At 12:08 PST, on two new questions for the rate
series (after the reward rule changes; after a patch switch): "Both questions make
sense to ask".
Their stored outputs under `Processed-Data/replay_content/models_per_bin_rate/` and
`models_per_stop_rate/` stay on disk. Paths are under
`src/continuum_swr_replay/analysis/` unless a path says otherwise.

Moved first, so that the series can use them:

| Old place | New place | Commit |
|---|---|---|
| `replay_models/rate/per_bin_rate_model.per_bin_rate_gof`, the time-rescaling and residual code of `scripts/replay_models/rate/plot_model_checking.py` | `replay_models/rate/model_checks.py` (`time_rescaling`, `time_rescaling_check`, `cumulative_residuals`, `isi_autocorrelation_window`, on a generic bin frame) and `src/continuum_swr_replay/visualization/model_check_plots.py` | cc40bcb2 |
| `replay_models/rate/duration_aware_history.lag_support`, `onset_offset_collinearity` | `replay_models/rate/history_checks.lag_support`, `anchor_collinearity` (on the column blocks the caller names) | 1346a3d7 |
| `replay_models/rate/stop_statistics.stop_cohort_counts` | `replay_models/choice/stay_leave.stop_cohort_counts` | 2588e8b6 |
| the fitter cross-check on the per-bin rung `M7r_time_histcos_rew` (`scripts/checks/compare_regression_to_current_fitters.per_bin_coefficients`) | `tests/analysis/regression/test_no_penalty_equals_current.py::test_poisson_fit_equals_statsmodels`, on a plain synthetic Poisson design | 62ab5681 |

Removed:

| Old place | What replaces it | Commit |
|---|---|---|
| `replay_models/rate/swr_contrast_rate.py`, `uncertainty_rate.py`, `post_outcome.py`; `scripts/replay_models/rate/fit_swr_contrast_rate.py`, `fit_uncertainty_rate.py`, `plot_uncertainty_rate.py`; `scripts/exploratory/_audit_covariate_accuracy.py` | planned: the series' value, uncertainty and kind steps; the content half of `scripts/figures/plot_swr_contrast_coefs.py` stays | 21b12890 |
| `model_specs` `SWR_CONTRAST_RATE_G_SPECS`, `SWR_CONTRAST_RATE_S_SPECS`, `SWR_CONTRAST_RATE_STOP_COVARS`, `MODEL_UNCERTAINTY_RATE`, the `MU_UNCERTAINTY_*` lists, `POST_OUTCOME_COVARIATES`, `POST_OUTCOME_RATE_RUNGS`, `PRIMARY_COHORT`, `POST_OUTCOME_COHORT`, `DESCRIPTIVE_RATE_RUNGS`; `runs/fit_provenance.load_fit_time_sd_reference` | none (the covariate columns and their registry rows stay) | 21b12890 |
| `replay_models/rate/per_stop_rate_model.py`, `MODEL_PER_STOP_RATE`, `scripts/replay_models/rate/fit_per_stop_rate_models.py`, `scripts/exploratory/_lagged_reward_kernel.py`, `_nonlocal_rate_fit.py`; the rate block of `scripts/replay_models/content/compare_event_source_models.py`; the per-stop cells of `notebooks/single_epoch_walkthrough` | planned: step 0 of the series (events per second of each kind), and the rate across event sources compared with the series | c7a63f49 |
| `replay_models/rate/per_bin_rate_ladder.py`, `per_bin_rate_model.py`, `rate_fit_statistics.py`, `duration_aware_history.py`, `ridge_history_cv.py`, `history_kernel_statistics.py`, `duration_history_simulation.py`, `replay_models/per_bin_design.py`; `scripts/replay_models/rate/fit_per_bin_rate_models.py`, `plot_per_bin_rate_models.py`, `plot_per_bin_rate_summary.py`, `plot_model_checking.py`, `fit_duration_aware_history_rate.py`, `fit_cross_history_ridge_cv.py`; `scripts/exploratory/_covariate_ranking.py`; `docs/design/duration_aware_history_simulation.md` | planned: the series' clock, reward and history steps and its held-out comparison; built: the visit rate model and its simulation (`rate/visit_rate.py`, `rate/visit_rate_simulation.py`) | 3c41b931 |
| `model_specs` `PerBinTerm`, `PerBinRateModelSpec`, `MODEL_PER_BIN_RATE`, `MODEL_CROSS_HISTORY_RATE`, `MODEL_CROSS_HISTORY_DURATION_RATE`, `MODEL_CROSS_HISTORY_LONG_RATE`, `PER_BIN_DESIGN`, `PER_BIN_HISTORY_ANCHORS`, `PER_BIN_HISTORY_COLUMNS`, `STOP_COVARIATES`, `time_course_spline`, `longest_history_window_s`; `behavior/design_constants` `TMAX`, `SPLINE_KNOTS`, `TMAX_ARRIVAL`, `ARRIVAL_SPLINE_KNOTS`, `ARRIVAL_CLOCK_COLUMN`; `replay_models/visit_design.arrival_spanning_stop_ids`, `shift_reward_lags_at_outcome`; `paths.CROSS_HISTORY_RIDGE_CV_DIR`, `paths.MODEL_SUBDIRS["per_stop_rate"]`; the catalog rows of the per-bin design's columns (`onset_lag*`, `cross_lag*`, `offset_lag*`, `cross_offset_lag*`, the `*hist_rcos_*` bases, `tc`, `time_since_outcome_known_s`) | none; `RATE_BIN_S` and the four history-lag constants stay | 3c41b931 |
| `replay_models/coefficient_statistics` `gated_exp_median_ratio`, `separated_fraction`, `known_fraction`, `fits_carrying`, `term_separation_statistics`, `rung_separation_range`, `audited_drop_statistics`; `replay_models/cohort_audit.stop_own_missing` | none (no caller was left) | 3c41b931 |
| `replay_models/rate/stop_statistics` `onset_rate_time_course`, `outcome_boundary_statistics`, `onset_time_statistics`, `reward_history_incomplete_statistics` | `rate/visit_clock_curves.py` for the model-free rates; `dwell_statistics` and `still_immobile_fraction` stay | 3c41b931 |
| `src/continuum_swr_replay/reported/behavior/rate.py` (`per_bin_values`, `per_bin_detail_values`, `per_stop_values`, `rate_contrast_separation_values`, `rate_contrast_audit_values`, `cohort_audit_values`), `reported/behavior/history.py` (`duration_aware_history_values`), the in-transit values of `summarize`, the stop- and onset-table values of `stop_table_values` other than dwell and survival, `TAGS["rate"]`, `TAGS["stay_leave_rate"]` | question 3.3 is "not computed" (planned: the series answers it); the dwell and survival values answer the new question 3.11; the stay/leave stop counts answer 3.5 | 3c41b931 |
| the runs `rate.per_bin.*`, `rate.per_stop.*`, `rate.swr_contrast.*`, `rate.uncertainty.at_well`, `rate.duration_aware_history.*`, `rate.fig.*` of `scripts/workflows/run_refits.py` | planned: the series' runs; `tables.timebin` (the event onset table) is still built | 21b12890, c7a63f49, 3c41b931 |

## The rate series' readings, 2026-11-29

The lead (2026-11-29): "1 is good." (plain rates of each kind), and no windows (D2, D3); every curve is read
in the same four ways (`docs/rate_series.md`, "The readings of every curve and coefficient"). Paths are
under `src/continuum_swr_replay/analysis/`. Branch `rate-series-readings`.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/rate/visit_rate_statistics.reward_effect_band`, `lag_curve_band`, `history_curve_band`, `_band` (removed) | `visit_rate_statistics.curve_over_animals`, one function for every curve table (the same simultaneous band, with the pointwise interval over animals and the counts) | fc400261 |
| `visit_rate_statistics.unit_estimands(fit)`, the coefficient of `rew` only | `unit_estimands(fit, estimand, scale=...)`, every read slope (`ESTIMANDS`) on a scale of `SCALES`; `summarize_estimands` groups by estimand and scale | fc400261 |
| none (new) | `replay_models/rate/plain_rates.py` (`plain_rates`, `summarize_plain_rates`); `replay_models/rate/event_rule_drop.py` (`expected_drop`, `lost_share`, `bin_rooms`, `event_durations`); `visit_rate_statistics.drift_curves`, `spread_over_days` | e540947f, d3d123b1, fc400261 |

## The older role-content models removed, 2026-12-02

The lead (2026-12-02): "remove the older modules in the cleanup". The content series
(`replay_models/content/content_series.py`, `docs/content_series.md`) replaced the role-content models of
Phase 6a; nothing else read them. Paths are under `src/continuum_swr_replay/analysis/`. Branch
`content-series`.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/content/role_content.py`: `ROLES`, `REFERENCE_ROLE`, `assign_roles`, `check_candidates`, `session_rows` and the row names | `replay_models/content/content_series.py`, the same names | d77bf2771 |
| the rest of `role_content.py`; `role_content_scenarios.py`, `role_content_simulation.py`, `role_content_statistics.py`, `uncertainty_scenarios.py`; their tests and `tests/analysis/replay_models/content/role_tables.py`; the `role_content` entry of `scripts/checks/run_simulations.py` | removed | d77bf2771 |
| `replay_models/declared_tests.py`: `ESTIMANDS`, `DECLARED_TESTS`, `BASELINES`, `PER_DAY`, `TESTED`, `Estimand`, `estimand`, the contrast classes (every entry was a role-content model's) | removed; the module keeps `KINDS` and `DIFFERENCE` | d77bf2771 |
| `content_series.previous_event_adjusted`, `_PREVIOUS_EVENT_MODELS`; `ROLE_LEVELS_PER_DAY`; `COUNT_APPLIES` | `content_series.PREVIOUS_EVENT_ADJUSTED`, `ALL_MODELS`; `PER_DAY`; `CLOCK_CURVES`, `BELIEF_SLOPES`, `COUNT_CURVES` | e5550e8c3, 617e9764d |
| `tests/analysis/replay_models/content/content_tables.py` | `tests/support/_content_series_tables.py` | 47dc55ec2 |


## The older simulation engine of the visit rate models retired, 2026-12-05

The lead (2026-12-05): "you can retire the old simulation engine". The rate series is simulated by
`replay_models/rate/simulated_response.py` and `forward_draw.py` (the rate series runner's
`--response simulated:<scenario>:<seed>`, `docs/rate_series.md`). Paths are under
`src/continuum_swr_replay/analysis/`. Branch `retire-old-simulation`.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/rate/visit_rate_simulation.spread_sessions` | `replay_models/rate/visit_tables.spread_sessions` (the rate series runner's `--max-sessions-per-animal`) | 8a051d90b |
| `visit_rate_simulation.synthetic_visit_rows`, `synthetic_cohort_rows` | `tests/support/_visit_rate_cohorts.py`, the same names (tests only) | 8a051d90b |
| `replay_models/rate/visit_rate_scenarios.PlantedClocks`, `constant_ratio`, `_from_curves`, `Planted` | `tests/support/_visit_rate_cohorts.py`: `PlantedClocks`, `constant_ratio`, `from_curves`, `Planted` (the expected counts only; the B2 projection truth `pooled` removed) (tests only) | 8a051d90b |
| `tests/analysis/replay_models/rate/test_visit_rate_simulation.py::test_the_engine_fits_each_unit_as_the_real_fit_does`, `::test_sessions_spread_over_each_animal` | `test_visit_rate.py::test_the_engine_fits_each_unit_as_the_real_fit_does` (with its cohort), `test_visit_tables.py::test_sessions_spread_over_each_animal` | 8a051d90b |
| the rest of `visit_rate_simulation.py` (`Config`, `QUICK`, `QUICK_COHORT`, `QUICK_CLOCKS`, `VALIDATION_COHORT`, `SCENARIOS`, `MODEL`, `PRIOR_SDS`, `FIT_BYS`, `DATA_SEED`, `DIFFERING_SEED`, `LOG_RATIO`, `FADE_S`, `DIFFERING_SD`, `RATE_TABLE_*`, `SMOOTHING`, `DESCRIPTIVE`, `TRUTH_FROM_REAL_COUNTS`, `simulation`, `table`, `model_name`, `real_cohort`, `smoothed_log_rate`, `shaped_clocks`) | removed | d4b35d7ee |
| the rest of `visit_rate_scenarios.py` (`ESTIMAND`, `ARRIVAL_CELLS`, `arrival_cell_edges`, `Projection`, `poisson_projection`, `interpolated_curve`, `no_effect`, `fading_ratio`, `session_log_ratios`, `differing_ratio`, `RateTable`, `rate_table_from_bins`, `rate_table_truth`) | removed | d4b35d7ee |
| `test_visit_rate_simulation.py` (the rest), `test_visit_rate_scenarios.py`; `tests/scripts/checks/test_run_simulations.py::test_a_config_file_is_passed_to_the_list`; the `visit_rate` entry of `scripts/checks/run_simulations.py` | removed | d4b35d7ee |

## The older mPFC analysis removed, 2026-12-05

The lead (2026-12-05): "we want a paper repo that is readable by an outside scientist who won't get confused
by old code". The older mPFC/OFC unit-GLM analysis was removed: `analysis/pfc/`, `scripts/pfc/`,
`visualization/glm_plots.py`, `reported/mpfc/{population,timing,swr_without_replay,followups,rate_cutoff}.py`
and their tests, the `paths` names of its outputs, its design docs (`docs/design/pfc_unit_glm_estimator.md`,
`pfc_marked_event_kernels.md`, `pfc_marked_model_family.md`) and question 4.1 (the series' 4.2 to 4.5 became
4.1 to 4.4). It fit a ridge-penalized Poisson GLM per unit on 2 ms bins of the immobile stops, with
peri-event spline kernels per event class, compared models by blocked held-out deviance against a null of
duration-matched non-event control windows redrawn R times, and added a content-marked kernel family, a
stop-context model and readings of response timing. The mPFC model series replaces it
([../mpfc_series.md](../mpfc_series.md)); the mpfc summary now holds only the series' values. The series' theta
test and matched windows are in `analysis/replay_models/mpfc/plain_responses.py`, and
`swr_without_non_local` and `artifact_dropped_events` in `mpfc_rows.py`.

What existed only there: event strength, ripple power and MUA rate as modifiers of the response; the next
patch switch; the represented arm's recent reward and uncertainty as modifiers; an OFC option on the runners
(no OFC result was ever reported); the matched-control null on real data.

Its stored outputs stay on disk: `Processed-Data/*_mPFC_modulation*.pkl` with their `.npy` and
`.provenance.json` files, `pfc_cohort_<area>.json`, `pfc_response_followups/`, `pfc_marked_kernels/` and
`pfc_marked_model_family/`. The last commit holding the code is `8f61dac10` (branch `mpfc-series`):
`git show 8f61dac10:src/continuum_swr_replay/analysis/pfc/` reads it.

## The older behavior model families retired, 2026-12-05

The lead (2026-12-05): a paper repository an outside scientist can read without old code. The
older behavior model families and the code only they used were retired; what each asked and what
answers it now is in [2026-12-retired-model-families.md](2026-12-retired-model-families.md). The
names below moved; everything else of those families was removed. Paths are under
`src/continuum_swr_replay/analysis/`. Branch `retire-old-families`.

| Old place | New place | Commit |
|---|---|---|
| `replay_models/content/simulation.py`: `SyntheticEnv`, `make_synthetic_env`, `make_bandit_track_graph` | `tests/support/_synthetic_track.py`, the same names (tests only) | 0d3562da5 |
| `tests/analysis/replay_models/choice/test_retrospective.py`: the tests of `event_tables/retrospective_metrics.py` | `tests/analysis/event_tables/test_retrospective_metrics.py` | 0d3562da5 |
| `tests/analysis/replay_models/choice/test_retrospective_empty_inputs.py` | `tests/analysis/event_tables/test_retrospective_empty_inputs.py` | 0d3562da5 |
| `tests/analysis/replay_models/choice/test_replay_aggregations_nan_propagation.py::TestChosenPatchFractionNaNPropagation` | `tests/analysis/event_tables/test_retrospective_metrics.py`, the same class | 0d3562da5 |
| `tests/analysis/replay_models/choice/test_id_uniqueness_preconditions.py::TestBuildEventPatchTablePrecondition` | `tests/analysis/event_tables/test_event_patch_table_ids.py` | 0d3562da5 |
| `tests/analysis/replay_models/test_recency_novelty_model_specs.py::test_novelty_timing_is_past_only` | `tests/analysis/replay_models/test_covariate_timing.py` | 0d3562da5 |
| `tests/analysis/regression/test_no_penalty_equals_current.py::test_content_rung_equals_current_fitter` | `::test_content_rung_equals_conditional_poisson` (against statsmodels' `ConditionalPoisson`) | 0d3562da5 |
| `scripts/replay_models/rate/describe_visit_clocks.session_port_experiences` (read by two tests) | `event_tables/prepare_data.cached_port_experiences` | 0d3562da5 |
| `replay_models/coefficient_statistics.py` (every function) | `group_range` only, the same module | 64077b042 |

## The series panels split, 2026-12-05

`visualization/rate_series_panels.py` read a series run, wrote a figure's record, held the
standards every series figure shares and drew the rate panels; the summary builders kept their own
copies of the reader's checks. Each job now has one home: one reader of a series run, used by the
figures and the builders; one module of the series figures' standards; the rate panels. Every name
kept its body, except where the row says. Paths are under `src/continuum_swr_replay/`. Branch
`series-panels`.

| Old place | New place |
|---|---|
| `visualization/rate_series_panels.py`: `SUMMARIES`, `BY_ANIMAL`, `COMPLETENESS`, `read_summaries`, `read_heldout_scores`, `check_same_fits`, `check_complete` (its two messages now worded as the builders' were), `figure_record`, `summaries_record`, `rates_record`, `heldout_record`, `HELDOUT_GAINS`, `HELDOUT_SUMMARY` | `analysis/replay_models/series_run_reader.py`, the same names |
| `visualization/rate_series_panels.py`: `heldout_tables`, `read_rate_heldout` | `analysis/replay_models/rate/rate_series_comparison.py`, the same names (a top-level `replay_models` module imports no family package) |
| `visualization/rate_series_panels.py`: `pinned_heldout_dir()` | `paths.series_heldout_dir("rate")` |
| `visualization/rate_series_panels.py`: `only_heldout_dir` (an import it passed on) | `analysis/replay_models/series_comparison.py`, where it is defined |
| `visualization/rate_series_panels.py`: `JOINT`, `KINDS`, `WIDTH`, `AXES_HEIGHT`, `ROW_GAP`, `TOP`, `BOTTOM`, `LEFT_IN`, `RIGHT_IN`, `LEFT`, `RIGHT`, `COLUMN_GAP`, `ROW_WIDTH_IN`, `JOINED_GAP`, `ANIMAL_LW`, `ANIMAL_ALPHA`, `MEAN_LW`, `BAND_ALPHA`, `BAND_EDGE_LW`, `BAND_EDGE_STYLE`, `BAND_EDGE_ALPHA`, `draw_band`, `MEAN_CURVES`, `OFF_AXIS_MARKER_SIZE`, `MAX_DECADES`, `VALUE_GROUPS`, `over_animals`, `values_over_animals`, `select`, `check_finite`, `check_drawn_summary`, `rate_ratio`, `draw_curve`, `has_difference`, `draw_difference_curve`, `draw_both_kinds`, `animal_values`, `summary_value`, `draw_values`, `value_group_ticks`, `VALUE_CELL_WIDTH_IN`, `VALUE_YLABELS`, `draw_value_cell`, `fixed_ticks`, `ratio_axis`, `decade_ratio_axis`, `mark_off_axis`, `ANIMAL_OFF_AXIS_MARKER_SIZE`, `observed_means`, `animal_lines`, `mark_lines_off_axis`, `observed_axis`, `CLOCK_LABELS`, `VISIT_AXES`, `GROUP_LABELS`, `two_line_groups`, `visit_time_axis`, `linear_axis`, `not_in_run`, `share_left_y_axis`, `set_title`, `name_kinds`, `events_in_table`, `events_by_kind`, `KIND_LEGEND_GAP_PT`, `draw_kind_legend`, `grid_figure`, `letter_panels`, `cell_axes`, `TERM_STEP`, `KIND_STEP`, `READING_STEP`, `HELDOUT_AXIS`, `HELDOUT_YLABEL`, `HELDOUT_TITLES`, `GROUP_GAP`, `animal_fits`, `planned_animals`, `draw_term_gains`, `STATE_STYLES`, `state_key_handles` | `visualization/series_figure_standards.py`, the same names |
| `visualization/content_series_panels.py`: `read_heldout(run_dir)`, `heldout_files_record(run_dir)` | `analysis/replay_models/series_run_reader.py`: `read_heldout(heldout)`, `heldout_files_record(heldout)`, given the held-out stage's settings folder |
| `visualization/content_series_panels.py`: `FIGURE5_HELDOUT_ENTRIES`, `FIGURE6_HELDOUT_ENTRIES` | `analysis/replay_models/content/content_series_comparison.py`, the same names |
| `analysis/replay_models/rate/rate_series_comparison.py`: `select_terms` | `analysis/replay_models/series_comparison.py`, the same name (the content family's lists use it) |
| `reported/behavior/common.py`: `COMPLETENESS`, `_require_whole` (removed: one copy) | `series_run_reader.COMPLETENESS`, `series_run_reader.check_complete` (the same refusals) |
| `reported/behavior/rate.py`: `_plan_fits` and the same-fits check in `read_rate_run`; the same check in `reported/mpfc/series.py:read_series_run` (removed: one copy) | `series_run_reader.check_same_fits` (the same refusals) |
| The pinned held-out stage built by hand (`reported/behavior/inputs.py`, `reported/mpfc/inputs.py`, `scripts/figures/generate_figure07.py`) or found by `series_comparison.only_heldout_dir` for the pinned content run (Figures 5, 6, S5, `reported/behavior/content_series.py`) | `paths.series_heldout_dir(family)`, with the content family's pin `paths.CONTENT_SERIES_HELDOUT` (the stage `only_heldout_dir` found); `only_heldout_dir` stays for a run named on the command line |
| `tests/visualization/test_rate_series_panels.py` | split: `tests/visualization/test_series_figure_standards.py`, `tests/analysis/replay_models/test_series_run_reader.py`, `tests/visualization/test_rate_series_panels.py` (the support marks and the wells) |

## The series' runner leaves the scripts, 2026-12-05

The runner of all three model series was a script named for one family,
`scripts/replay_models/rate/_rate_series_run.py`, which `src/` could not import. Its parts that
need no model went to the run infrastructure, the rest to `analysis/replay_models/` as the
series' runner, which imports no family package; each family registers its `Family` in the
runner's `FAMILIES`. Paths are under `src/continuum_swr_replay/` unless they start with
`scripts/` or `tests/`. Branch `series-runner`.

| Old place | New place | Commit |
|---|---|---|
| `rate/visit_rate.KIND_GIVEN_AN_EVENT` (`replay_models/`) | `replay_models/visit_design.KIND_GIVEN_AN_EVENT` | b0487fd11 |
| `scripts/replay_models/rate/_rate_series_run.py`: `ALLOW_REAL`, `truth_path`, `write_pickle`, `read_cohort`, `safe`, `analyzed_sessions`, `plan_path`, `REPO`, `code_state`, `STAGES`, `STAGES_OF_STORED_OUTPUTS`, `Piece`, `cohort_path`, `fit_path`, `status_path`, `claim_path`, `claim_alive`, `clear_claims`, `LABEL_COLUMNS`, `without_labels`, `setup_device`, `record_output`, `remove_outputs`, `finished`, `SourceNotReady`, `require_source`, `stage_parser`, `exit_on_failure` | `runs/series_pieces.py`, the same names | 9b8d24242 |
| `scripts/replay_models/rate/_rate_series_run.py`: every other name but those below (`Response`, `Plan`, `Family`, `FAMILIES`, `KINDS`, `pieces`, `run_stage`, `provenance`, `make_plan`, `stage_main`, the shared stage functions, the held-out settings) | `analysis/replay_models/series_runner.py`, the same names; `FAMILIES` starts empty and each family registers itself | 9b8d24242 |
| `scripts/replay_models/rate/_rate_series_run.py`: `design_cohort`, `rate_fit` and `FAMILIES["rate"]` | `analysis/replay_models/rate/rate_series_family.py` | 9b8d24242 |
| `scripts/replay_models/rate/_rate_series_run.py`: `content_fit`, `content_fit_family`, `save_content_fit`, `load_content_fit`, `FAMILIES["content"]`, `FAMILIES["mpfc"]` and their helpers | `scripts/replay_models/_series_families.py` | 9b8d24242 |
| `scripts/replay_models/rate/fit_rate_series.py`: `cohort_piece`, `simulated_cohort_piece`, `write_cohorts` | `analysis/replay_models/rate/rate_series_family.py` | 9b8d24242 |
| `scripts/replay_models/rate/read_rate_series.py`: `CURVE_TABLES`, `reading_tables`, `drop_table`, `rates_piece`, `summaries` | `analysis/replay_models/rate/rate_series_family.py` | 9b8d24242 |
| `scripts/replay_models/content/read_content_series.py`: `RATES_FIT_BY`, `CURVE_TABLES`, `reading_tables`, `FITTED_MODEL`, `FITTED_FIT_BY`, `fitted_share_tables`, `COMPARED`, `model_comparisons` | `analysis/replay_models/content/content_series_readings.py` | 9b8d24242 |
| `analysis/replay_models/rate/series_io.records_path` | `runs/series_pieces.records_path` | 9b8d24242 |
| `analysis/replay_models/rate/visit_tables.spread_sessions`, `WITHOUT_ROWS` | `runs/series_pieces.py`, the same names | 9b8d24242 |
| `tests/analysis/replay_models/rate/test_visit_tables.py` | `tests/runs/test_series_pieces.py` | 9b8d24242 |
| `tests/scripts/replay_models/rate/test_rate_series_runner_dependencies.py` | `tests/analysis/replay_models/test_series_runner_dependencies.py` | 9b8d24242 |
| `tests/scripts/replay_models/content/test_fitted_shares.py` | `tests/analysis/replay_models/content/test_fitted_shares.py` | 9b8d24242 |

## The content family leaves the scripts, 2026-12-05

The content family's `Family` entry, its fit adapters and its stages were in the scripts, because
three modules both families share lived in `rate/` (which `content/` may not import): the store of a
series' fits, the input tables, and the cohort step the content rows read the rate design's bins and
not-at-risk starts from. Those moved to the top of `analysis/replay_models/`, and the content family
registers itself from `content/content_series_family.py`, as the rate family does. Paths are under
`src/continuum_swr_replay/analysis/replay_models/` unless they start with `scripts/` or `tests/`.
Branch `content-family`. No body changed; `visit_rate` still imports `CohortRows`, which the stored
rate cohorts name there.

| Old place | New place | Commit |
|---|---|---|
| `rate/visit_rate.py`: `CohortRows`, `cohort_rows`, `not_at_risk_starts`, `EXPOSURE`, `RESPONSE` (and `_require_int_counts`, `_label_counts`, `_counted`, `_kind`) | `visit_cohort.py`, the same names (`visit_rate` imports `CohortRows`, `EXPOSURE`, `RESPONSE`, `_counted`) | 3fe606599 |
| `rate/event_history.py`: `history_columns`, `lag_lists`, `MAX_LAG_S`, `MIN_LAG_S`, `SAME_KIND_LAGS`, `OTHER_KIND_LAGS` | `visit_cohort.py`, the same names (`event_history` imports all but `history_columns`) | 3fe606599 |
| `rate/series_io.py`: `FIT_FORMAT`, `FitFamily`, `models_digest`, `save_fit` and `load_fit` with a family given | `series_io.py` (`save_fit(fit, path, family)`, `load_fit(path, family)`, and `fit_header`) | 3fe606599 |
| `rate/series_io.py`: `save_fit(fit, path)`, `load_fit(path)` of a rate fit | stay, on `series_io.py`; `rate_fit_family` names a rate family's header | 3fe606599 |
| `rate/visit_tables.py` (whole) | `visit_tables.py` | 3fe606599 |
| `rate/plain_rates.py`: `AXES`, `MIN_AT_RISK_S`, `OBSERVED_STATES`, `OPEN_ENDED_CELL`, `NO_AT_RISK_TIME_IN_CELL`, `no_rate_reasons`, `with_rates`, `axis_cells`, `bin_cells`, `cell_totals` | `series_readings.py`, the same names (`plain_rates` imports those it uses) | 3fe606599 |
| `rate/content_weighted_rates.py` (whole) | `content/content_weighted_rates.py` | 3fe606599 |
| `scripts/replay_models/_series_families.py`: `content_fit`, `content_fit_family`, `save_content_fit`, `load_content_fit`, `FAMILIES["content"]` and their helpers | `content/content_series_family.py` | 3fe606599 |
| `scripts/replay_models/content/fit_content_series.py`: `make_plan`, `cohort_piece` | `content/content_series_family.py` (with `FAMILY`) | 3fe606599 |
| `scripts/replay_models/content/read_content_series.py`: `event_shares`, `rate_tables`, `session_bins`, `bins_source`, `rates_piece`, `RATE_SUMMARIES`, `rate_summaries`, `summaries` | `content/content_series_family.py` | 3fe606599 |
| `tests/analysis/replay_models/rate/test_content_weighted_rates.py` | `tests/analysis/replay_models/content/test_content_weighted_rates.py` | 3fe606599 |

## The content series' cohort step leaves `content/`, 2026-12-05

The mPFC series builds an mPFC day's events from the content series' cohort rows, and `mpfc/` may
not import `content/`. The cohort step, its helpers and the rows' column names moved to the top of
`analysis/replay_models/`, as the rate design's cohort step did (`visit_cohort.py`); the models'
term keys, terms and tables stay in `content/content_series.py`, which imports the column names it
reads. Paths are under `src/continuum_swr_replay/analysis/replay_models/` unless they start with
`tests/`. Branch `content-cohort`. No body changed but one line of `content_rows`: it read its two
belief columns from `BELIEF_SLOPES` (term key -> column, model code, which stays) and now reads
`BELIEF_COLUMNS` (the same columns in the same order; a test holds the two together).

| Old place | New place |
|---|---|
| `content/content_series.py`: `content_rows`, `ContentCohort`, `session_rows`, `assign_roles`, `check_candidates`, `arm_reward_lags`, `arm_visit_lags`, `left_patch_of`, `leave_out_not_at_risk`, `NOT_AT_RISK_LEFT_OUT`, `reference_log_duration`, `CANDIDATE_ARM_COLUMNS` (and `_session_covariates`, `_TABLE_COLUMNS`, `_missing_counts`, `_median_log_duration`) | `content_cohort.py`, the same names |
| `content/content_series.py`: the rows' columns and settings `RESPONSE`, `UNIT`, `ARM`, `ROLE`, `KIND`, `ROLES`, `REFERENCE_ROLE`, `VISIT`, `REWARD`, `VISIT_REWARDED`, `ARRIVAL`, `LEAVING`, `TRIAL`, `CUR`, `OTH`, `LEAF`, `REW_X_CUR`, `LEFT_PATCH`, `ARM_REWARD_LAGS`, `ARM_VISIT_LAGS`, `VALUE_ARM`, `UNCERT_ARM`, `EVIDENCE_ARM`, `SINCE_VISIT`, `NEVER_X_OTH`, `OTH_VISITED`, `LEN`, `EVENT_START`, `EVENT_END`, `RULE_CHANGE_APPLIES`, `PATCH_SWITCH_APPLIES`, `LOG_COUNT`, `LEN_X_ROLE`, `RECENCY_TRIALS` | `content_cohort.py`, the same names (`content_series` imports those it reads, so `content_series.ARM` and the like still work) |
| `content/content_series.py`: `BELIEF_SLOPES` read by `content_rows` | `content_cohort.BELIEF_COLUMNS` (`BELIEF_SLOPES` stays) |
| `tests/analysis/replay_models/content/test_content_series.py` and `test_content_series_rows.py`: the cases of the rows and their covariates by hand, and of `leave_out_not_at_risk` and `session_rows` | `tests/analysis/replay_models/test_content_cohort.py` |
| `tests/analysis/replay_models/content/test_not_at_risk.py` | `tests/analysis/replay_models/test_not_at_risk.py`, but for `test_a_left_out_event_stays_the_previous_event_of_its_visit` (it reads `with_previous_events`), now in `test_content_series.py` |

## The detection comparison's colors join the palettes, 2026-12-05

`visualization/inventory_examples.py` held only two colors and `detector_color`; they moved into
`visualization/palettes.py` with the other colors. Branch `simplify-figures`.

| Old place | New place |
|---|---|
| `visualization/inventory_examples.py`: `ANIMAL_POSITION_COLOR`, `MEMORYLESS_COLOR`, `detector_color` | `visualization/palettes.py`, the same names |
| `tests/visualization/test_inventory_examples.py` | `tests/visualization/test_palettes_and_intervals.py` (`test_detector_colors_follow_the_paper_families`) |

## The mPFC family leaves the scripts, 2026-12-05

The mPFC family's `Family` entry and its stages were in the scripts, as the content family's had been.
They moved into `mpfc/`, which reads only the shared modules (`series_runner`, `visit_cohort`,
`content_cohort`), and the mPFC family registers itself from `mpfc/mpfc_series_family.py`, as the
rate and content families do. `scripts/replay_models/_series_families.py` stays, with only the
imports of the three family modules (a module at the top of `analysis/replay_models/` may not import
the subpackages). Paths are under `src/continuum_swr_replay/analysis/replay_models/` unless they
start with `scripts/` or `tests/`. Branch `mpfc-family`. No body changed but the dropped module alias
(`mrun.`) and, in `make_plan` and `cohort_piece`, the local that held `inputs()`, now `run_inputs`.

| Old place | New place | Commit |
|---|---|---|
| `scripts/replay_models/mpfc/_mpfc_run.py` (whole: `NAME`, the days and pieces, the paths, `COHORT_FORMAT`, `cohort_file`, the truth files, `prepared_day`, `Inputs`, `source_record`, `real_day_rows`, `load_inputs`, `inputs`, `fit_settings`) | `mpfc/mpfc_series_family.py`, the same names (with `FAMILY`) | 21ef21ebe |
| `scripts/replay_models/_series_families.py`: `FAMILIES["mpfc"]` and its helpers | `mpfc/mpfc_series_family.py` (`pieces`, `depends_on`, `truth_files` are its own functions) | 21ef21ebe |
| `scripts/replay_models/mpfc/fit_mpfc_series.py`: `plan_parser`, `planned_days`, `search_settings`, `make_plan`, `cell_choice`, `cohort_piece`, `fit_piece` (and `_cells_argument`) | `mpfc/mpfc_series_family.py`, the same names | 21ef21ebe |
| `scripts/replay_models/mpfc/read_mpfc_series.py`: `read_piece`, `truth_of`, `truth_tables`, `cell_counts`, `summarize_piece` | `mpfc/mpfc_series_stages.py`, the same names | 21ef21ebe |
| `scripts/replay_models/mpfc/assess_mpfc_series.py`: `FOLD_STARTS`, `CHECK_TABLES`, the held-out and checks pieces and tables, `WORK` | `mpfc/mpfc_series_stages.py`, the same names | 21ef21ebe |

## The scripts' shared modules join the package, 2026-12-05

The modules the scripts shared were `_`-prefixed files under `scripts/`, which a script
imported only after putting the repository root on `sys.path`. Each moved whole into the
package it serves, so that a script imports only `continuum_swr_replay`. Paths are under
`src/continuum_swr_replay/` unless they start with `scripts/` or `tests/`. Branch
`script-imports`.

| Old place | New place | Commit |
|---|---|---|
| `scripts/checks/_report.py` (moved to `runs/report_text.py` in d7f75192d, then removed: nothing imported it) | removed | 8b6b4297e |
| `scripts/checks/_regression_reference.py` | `analysis/regression/reference_cases.py` | 821e91a5a |
| `scripts/checks/_mgcv_data_sets.py` | `analysis/regression/mgcv_data_sets.py` | 821e91a5a |
| `scripts/checks/_memoryless_reference.py` | `analysis/detection/memoryless_sequence/matlab_reference.py` | 95824f50e |
| `tests/scripts/checks/test_memoryless_reference.py` | `tests/analysis/detection/memoryless_sequence/test_matlab_reference.py` | 95824f50e |
| `scripts/event_evidence/_per_event_run.py` (its log format goes to each runner's `main`) | `analysis/event_evidence/per_event_run.py` | c83b98311 |
| `tests/scripts/event_evidence/test_per_event_run.py` | `tests/analysis/event_evidence/test_per_event_run.py` | c83b98311 |
| `scripts/event_properties/_per_epoch_run.py` | `runs/per_epoch_run.py` | b92b641e8 |
| `scripts/event_properties/_epoch_counts.py` | `analysis/event_tables/epoch_counts_run.py` (`analysis/event_properties/` may import neither `detector_comparison` nor `event_tables`) | d6ce84b24 |
| `scripts/tables/_table_runner.py` (its log format goes to each driver's `main`) | `analysis/event_tables/table_runner.py` | d6f4133e5 |
| `scripts/detector_comparison/_report.py` | `analysis/detector_comparison/report_inputs.py` | 3d3debfff |
| `scripts/figures/_draft_inputs.py` | `visualization/draft_inputs.py` | 095e45b05 |
| `scripts/figures/_covariate_stretch.py` | `visualization/covariate_stretch.py` | 095e45b05 |
| `tests/scripts/figures/test_draft_inputs.py` | `tests/visualization/test_draft_inputs.py` | 095e45b05 |
| `tests/scripts/figures/test_covariate_stretch.py` | `tests/visualization/test_covariate_stretch.py` | 095e45b05 |
| `scripts/replay_models/_series_families.py` | `analysis/replay_models/families/__init__.py` (the one place that imports `rate`, `content` and `mpfc`; nothing in `src/` imports it) | 3ae03c3fe |
| `scripts/replay_models/rate/launch_rate_series.py` (it launches every family) | `scripts/replay_models/launch_series.py` | 45db43c64 |
| `scripts/decoding/_decode_runner.py` (its one importer since the ContFrag runner retired; `run_decode(runner, ...)` renamed `decode_epoch`) | `scripts/decoding/run_decoding_bandit.py` | ecd45ced3 |

## The assistant's working files, removed 2026-12-05

The assistant's review reports (`.claude/docs/reviews/`), research notes (`.claude/research/`), memory
copies (`.claude/projects/`), command file (`.claude/commands/`) and finished plans were in the
repository under `.claude/` up to commit `aabfb0c7eb60`. They can be read there with
`git show aabfb0c7eb60:<path>` (`git ls-tree -r aabfb0c7eb60 .claude/docs/reviews` lists a folder). The
repository's tracked `.DS_Store` files went with them, and `.gitignore` now ignores the whole of
`.claude/research/` and every `.DS_Store`.

The plan folders removed under `.claude/docs/plans/` were `code-organization`, `hmm-to-beta-covariates`,
`memoryless-simulation-controls`, `nonswr-uncertainty-rate`, `package-readability-refactor`,
`per-bin-rate-models`, `pfc-atwell-cohort`, `pfc-fig4-recut`, `pfc-marked-family-v2`,
`rate-content-dissociation`, `readability-decomposition`, `regression-pipeline-fixes`,
`review-fixes-2026-10-29`, `simplify-cross-cutting`, `full-pipeline-refresh`, `simplify-workarounds`
and `reported-values` (implemented), and `regression-integrity-fixes`, `covariate-harmonization`,
`rate-content-followups`, `replay-tables-correctness-audit`, `pfc-response-followups` and
`review-findings-fixes` (about retired model families, never carried out). The folder `2026-04-legacy`
(the April 2026 plans) went too, and so did `joint-replay-departure` and `integrative-replay-roadmap.md`,
whose model ideas are in `docs/design/2026-12-05-joint-models-of-replay-and-leaving.md`. The finished phases 1, 2 and 3
of the `regression-convention` plan (`phase-1-shared-fitter.md`, `phase-2-convention-tools.md`,
`phase-3-visit-tables.md`) went too (the folder was removed 2026-12-06; its decision tables are in [2026-12-06-series-decision-records.md](2026-12-06-series-decision-records.md), the rest in the git history before `cd4095d45`). The test of the covariate-provenance CSV of the reviews
(`tests/analysis/replay_models/test_provenance_csv.py`) went with that file.

## The per-session decode screen retired, 2026-12-05

The lead (2026-12-05): "Remove". The per-session decode screen and its raw-statistics companion were
last run in April 2026, before the re-decode; nothing read their output (`quality_summary.csv`), and
the paper's decoder numbers come from `scripts/decoding/measure_decoder_quality.py`. Read them at the
commit before this branch (`retire-quality-screen`), 2551581dd. Branch `retire-quality-screen`.

| Removed | What it was |
|---|---|
| `scripts/checks/run_quality_metrics.py` and its two tests | the screen: decoding quality metrics and flags of every epoch, written to `quality_summary.csv` with plots |
| `scripts/checks/compute_hpc_raw_stats.py`, `analysis/decode_quality/hpc_raw_stats.py` and their tests | raw HPC spike statistics and transition-matrix flags the screen merged in |
| `analysis/decode_quality/quality_metrics.py`: `compute_session_quality_summary`, `compute_non_local_during_movement`, `compute_behavior_state_breakdown`, `compute_bout_nonlocal_dominance`, `compute_running_error_tail`, `compute_error_by_track_segment`, `compute_no_spike_firing_correspondence` | the summary and the metrics only it called; their tests went with them |

## The many-responses entry above its searches, 2026-12-05

`responses.py` imported `per_response.py` and `interleaved.py` inside `select_response_penalties`,
and both import `responses.py`: a module cycle inside `analysis/regression/`, which the package rule
of `tests/repository/test_import_layering.py` could not see (its rule `no_module_cycles` now does).
The entry moved whole into a new module above the three, so `responses.py` imports neither; its two
function-local imports became the new module's imports. Paths are under
`src/continuum_swr_replay/analysis/regression/`. Branch `regression-cycle`.

| Old place | New place |
|---|---|
| `responses.select_response_penalties` (moved) | `response_search.select_response_penalties` |

## The fitter's names that cross modules made public, 2026-12-05

In `responses.py`, `per_response.py`, `interleaved.py` and `reml.py` of
`src/continuum_swr_replay/analysis/regression/`, every private name another module of the package
imported lost its leading underscore, in its module, its importers, the tests and the docs; nothing
else changed. Four stay private, because the public name is a keyword or would be shadowed by a
parameter or a local where it is used: `interleaved._pass`, `reml._search`, `reml._log_pdet` and
`reml._rotate`. Branch `regression-cycle`.

| Old name (renamed) | New name |
|---|---|
| `responses._ResponseEvaluator`, `responses._Responses`, `responses._check_rho`, `responses._continued`, `responses._converged_parts`, `responses._derivatives`, `responses._information_and_score`, `responses._initial_from_diagonal`, `responses._initial_penalties`, `responses._linear_predictor`, `responses._pooled_result`, `responses._response_fits`, `responses._scored`, `responses._screen`, `responses._sorted_by_fit`, `responses._summaries`, `responses._summarized`, `responses._weighted_diagonals` | the same names without the underscore |
| `interleaved._relative_change`, `interleaved._saturated`, `interleaved._steps_each`, `interleaved._stopped`, `interleaved._to_halve`, `interleaved._working_each` | the same names without the underscore |
| `reml._HeldEvaluator`, `reml._at_boundary`, `reml._block_masks`, `reml._by_status`, `reml._check_blocks`, `reml._coefficient_derivatives`, `reml._grid_start`, `reml._held_blocks`, `reml._laplace_summary`, `reml._named_coordinates`, `reml._null_dimension`, `reml._penalty_stack`, `reml._positions`, `reml._ranks`, `reml._rotate_both`, `reml._summed` | the same names without the underscore |

## The test shard runner replaced by pytest-xdist, 2026-12-05

`scripts/checks/run_test_shards.py` and its test are removed. `pytest -n N --dist loadfile` does the
same (a test file in one process), and the full suite took the same 22 minutes with either on about
50 cores. `pytest-xdist` is in the development tools (`pyproject.toml`); how to run it is in
`tests/README.md` ("Running in parallel"). Read the removed runner at commit 1efb8d5c9.

## The SWR, artifact and Carey runners' logic joins the package, 2026-12-05

The three runners in `scripts/detection/` keep their command lines, outputs and the steps their
docstrings list; what computes moved, whole, into new modules (paths under
`src/continuum_swr_replay/analysis/`). The SWR runner's `_detect` was cut in two at the line where
the Kay version check begins (`animal, day = parse_nwb_filename(...)`): its lines before it are
`swr_epoch.detect_swr_epoch`, which returns the arrays the check and the outputs read, and its lines
from there to the record's `kay_version_check` entry are `kay_version.epoch_kay_check`; the tables
and their stamp stay in the runner. The Carey runner's `_detect` was cut where the tables are
stamped. Two duplicates became one, each shown equal on the runners' tests' inputs and on edge cases
before the copy was removed: the artifact runner's inline cut to the position span is
`detection_inputs.position_span_samples`, which the SWR and Carey runners call, and the SWR and
Carey runners' two `observation_table`s write through `observed_stretches.stretch_table`. Branch
`runner-detection`.

| Old place | New place |
|---|---|
| `scripts/detection/run_swr_detection.py`: `_detect`, its lines up to the Kay check (split) | `detection/swr_epoch.py`: `detect_swr_epoch` |
| `scripts/detection/run_swr_detection.py`: `observation_table`, `measured_rate`, `choose_zugaro_channel`, `detection_channels`, `filter_detected_events` (moved) | `detection/swr_epoch.py` (`observation_table` now writes through `stretch_table`) |
| `scripts/detection/run_swr_detection.py`: `_detect`, its Kay-check lines (split) | `detector_comparison/kay_version.py`: `epoch_kay_check` |
| `scripts/detection/run_swr_detection.py`: `SPYGLASS_INPUTS_KAY`, `kay_on_spyglass_inputs`, `within_span`, `kay_check_counts` (moved) | `detector_comparison/kay_version.py` |
| `scripts/detection/run_carey_detection.py`: `_detect`, its lines before the stamp (split) | `detection/carey_epoch.py`: `detect_carey_epoch` |
| `scripts/detection/run_carey_detection.py`: `observation_table` (removed: duplicate) | `detection/observed_stretches.py`: `stretch_table` |
| `scripts/detection/run_artifact_detection.py`: `reference_lfp` (moved) | `detection/artifacts/lfp_inputs.py` |
| `scripts/detection/run_artifact_detection.py`: `_detect`'s inline cut to the position span (removed: duplicate) | `detection/detection_inputs.position_span_samples` |

## Spike evidence and event features: logic out of their runners, 2026-12-05

Two runners kept the code that computes in the script. It moved whole (name, signature and body
unchanged) into new modules of the package, so no summary's code record changes; the scripts keep
their names, command lines and outputs, and drive the loop over epochs. Paths are under
`src/continuum_swr_replay/`. Branch `runner-features`.

| Function | From | To |
|---|---|---|
| `load_marks`, `events_with_map_in_left_out_bins`, `analyze_session` | `scripts/event_evidence/analyze_event_spike_evidence.py` | `analysis/event_evidence/spike_evidence_epoch.py` |
| `GROUP_ORDER`, `GROUP_COLORS`, `render_session_figures` | `scripts/event_evidence/analyze_event_spike_evidence.py` | `visualization/spike_evidence_figures.py` |
| `INVENTORY_TABLES`, `_EpochRefused`, `_require_requested`, `_memoryless_run`, `memoryless_input_mismatch`, `_missing_ms`, `_counts`, `epoch_tables` | `scripts/detector_comparison/run_event_features.py` | `analysis/detector_comparison/feature_epoch.py` |

Removed, on the lead's decision (2026-12-05): `summarize` and `per_animal_medians` of
`scripts/event_evidence/analyze_event_spike_evidence.py`, with the files they wrote,
`event_spike_evidence_summary.csv` and `event_spike_evidence_per_animal.csv`. Nothing read them,
and their medians pooled the rows of an animal, while the reported statistic
(`analysis/event_properties/event_statistics.py:spike_evidence_statistics`, which the script
still prints) takes rows, then epochs, then animals.

## The runners' shared pieces leave the scripts, 2026-12-05

The memoryless runner's GPU cluster (a `LocalCUDACluster` whose workers each get their share of
the CPUs for BLAS and OpenMP) moved whole into `runs/`, beside the decoders' batch loop; `dask` is
imported inside `cuda_cluster`, so importing `runs` loads no dask. The two detection-comparison
reports' identical detector label became one function in the module they share. Paths are under
`src/continuum_swr_replay/` unless they start with `scripts/` or `tests/`. Branch `runner-reports`.

| Function | From | To |
|---|---|---|
| `THREAD_VARIABLES`, `available_cpus`, `worker_thread_environ`, `environment_holding`, `cuda_cluster` | `scripts/detection/run_memoryless_detection.py` | `runs/gpu_cluster.py` |
| `TestWorkerThreads`, `TestWorkerXlaFlags` | `tests/scripts/detection/test_run_memoryless_detection.py` | `tests/runs/test_gpu_cluster.py` |
| `_label` (identical in both reports; now `label`) | `scripts/detector_comparison/report_event_features.py`, `report_inventory_comparison.py` | `analysis/detector_comparison/report_inputs.py` |

## The state-evidence runner leaves the scripts, 2026-12-05

`scripts/event_evidence/run_state_evidence.py` kept the driver (arguments, the loop over the
epochs, their reuse, the records, the pooled summary, the README); what computes one epoch went to
`analysis/event_evidence/state_evidence/epoch.py` and the run's diagnostic figures to
`visualization/state_evidence_panels.py`, the same names. `LabelSet`, `label_probabilities` and
`checked_halves`, which only served the removed runner of Task 13's half decodes, were removed (the
lead's decision); `epoch_table`, `label_set_table` and `run_epoch` lost their label-set argument,
and their default output is unchanged. Paths are under `src/continuum_swr_replay/` unless they
start with `scripts/` or `tests/`. Branch `runner-state-evidence`.

| Old place | New place |
|---|---|
| `scripts/event_evidence/run_state_evidence.py`: `SEED`, `N_STORED_CHECK_BINS`, `LIBRARY_CHECK_BINS`, `STORED_MAX_REL`, `LIBRARY_MAX_REL`, `PROBABILITY_SUM_TOLERANCE`, `PROBABILITY_COLUMNS`, `SHARED_COLUMNS`, `ENCODINGS`, `decode_files`, `stored_log_likelihood`, `relative_error`, `time_held_out_record`, `epoch_table`, `label_set_table` | `analysis/event_evidence/state_evidence/epoch.py` |
| `scripts/event_evidence/run_state_evidence.py`: `OKABE_ITO`, `BOUT_FIGURE`, `CALIBRATION_FIGURE`, `BIN_CENTERS`, `figure_bouts`, `figure_calibration`, `figure_silence`, `_error_bars`, `_plot_estimates` | `visualization/state_evidence_panels.py` |
| `scripts/event_evidence/run_state_evidence.py`: `LabelSet`, `label_probabilities`, `checked_halves` | removed |
| `tests/scripts/event_evidence/test_run_state_evidence.py::test_points_without_an_interval_get_no_bar` | `tests/visualization/test_state_evidence_panels.py` |

## Names after the runner moves, 2026-12-05

- `state_evidence/epoch.label_set_table` is `epoch_rows`: with the label sets gone it makes the epoch's rows.
- `detector_comparison/feature_epoch._EpochRefused` and `_require_requested` are `EpochRefused` and
  `require_requested`: the event-features runner and a test import them.
- `scripts/event_evidence/analyze_event_spike_evidence.py` no longer ignores every `UserWarning`,
  `FutureWarning` and `DeprecationWarning` from its import on (the last of the blanket warning filters).

## The mPFC series' synthetic days out of the tests, 2026-12-05

`tests/analysis/replay_models/mpfc/mpfc_days.py` is
`src/continuum_swr_replay/analysis/replay_models/mpfc/synthetic_days.py` (the same names: `day_rows`,
`bump`, `summed_kernel`, `with_counts`, `lead_in`, `spikeless_lead_in`, `close_visits`, `STEP`, `DAY`,
`EPOCHS`). `scripts/checks/compare_mpfc_series_to_mgcv.py` imported it from `tests`, so the script ran
only from the repository root; the tests and the script now import it from the package.

## The content rows' event end is the last sample, 2026-12-06

The lead, 2026-12-06: "Make event end last sample". `content_cohort.EVENT_END` (`event_end_s`) on the content
rows was `event_start_s + event_duration_s`, one sample interval (2 ms) after the event's last sample; it is now
the event table's `event_end_s`, the last sample, as everywhere else. The duration is carried on the rows as
`content_cohort.EVENT_DURATION` (the table's `event_duration_s`, the number of samples times the sample
interval).

| Old place | New place |
| --- | --- |
| `content_cohort.content_rows`: `EVENT_END` = start + duration | the table's `event_end_s` (2 ms earlier) |
| `plain_shares.event_class_shares`: the length `EVENT_END - EVENT_START` | the rows' `content_cohort.EVENT_DURATION` (unchanged in value) |
| `content_series.previous_event_shares`: `prev_*_lag_s` from start + duration | from the last sample (2 ms longer, the rate series' `lag_from_end_s`) |
| `content_series_checks.successive_overlap`: the gap from start + duration | from the last sample (2 ms longer) |
| `plain_shares.observed_shares`, the length's cells: the length as it is | the length plus `visit_design.TIME_TOLERANCE_S`, so that a length on a cell's lower edge is in that cell |

The mPFC series builds its non-local event sets from the content rows (`mpfc_rows.nonlocal_event_sets`), so
their `event_end_s` moves too, and the mPFC test
`test_the_nonlocal_sets_are_the_rate_series_events` fails on this branch by 0.002 s, expected until the mPFC
series adapts (its builder passes the span as the duration). Runs made before this change (the pinned
`paths.CONTENT_SERIES_RUN`) hold rows with the old end and no `event_duration_s` column.

## Private names other modules import became public, 2026-12-06

- `reported/behavior/common.py` helpers `_rows_where`, `_one_row`, `_finite`, `_without_value_note`,
  `_not_stored_value`, `_summary_values`, `_bounded` are `rows_where`, `one_row`, `finite`, `without_value_note`,
  `not_stored_value`, `summary_values`, `bounded` in the new `reported/series_values.py`; the rate, content and
  mPFC builders import them from there.
- `reported/events/common.py`: `_animal_range_values`, `_RUN_GROUPS`, `_per_spike_interval`, `_share_interval`,
  `_interval_and_animals_positive` lost their underscore.
- `detector_comparison/features`: `_grid_rows`, `_over_rows`; `memoryless_sequence/detect._is_above`;
  `memoryless_sequence/likelihood._drop_the_unreachable_row`; `data_loaders/lfp._ripple_keys`;
  `event_evidence/restriction_windows`: `_window_bounds`, `_check_facts_time`;
  `event_evidence/state_evidence/windows`: `_valid_starts`, `_with_keys`;
  `event_tables/_common._EVENT_SEQUENCE_TABLE_COLUMNS`; `runs/series_pieces._without_times`: all lost their underscore.
  `series_pieces._status`, `_CURRENT` and `_DEVICE` stay private (see the commit message).

## The cumulative drawer out of the held-out gain panels, 2026-12-06

`visualization/heldout_gain_panels.draw_cumulative_by_animal` is `visualization/distribution_panels.draw_cumulative_by_animal`
(the same body, its mean now taken with `shared_statistics.animal_mean`): the drawer of a cumulative distribution, a thin
line per animal and their mean, which Figure 4c and Supplementary Figure S3b call. `heldout_gain_panels` keeps only the
held-out gain drawing.

## Definitions removed because nothing called them, 2026-12-06

A syntax-tree pass found these without a caller in `src/` or `scripts/`; each was re-checked by grep and
its tests went with it. Paths are under `src/continuum_swr_replay/`.

| Place | Removed |
|---|---|
| `analysis/shared_statistics.py` | `benjamini_hochberg`, `akaike_information_criterion`, `bayesian_information_criterion`, `mcfadden_pseudo_r2`, `session_median_statistics`, `day_level_test`, `session_mean_curve`, `animal_balanced_curve`, `animal_curve_sem` (`signed_rank_p` stays: `estimand_summary` calls it) |
| `analysis/behavior/` | `covariates/context.trial_context_at_times`, `covariates/definitions.QVALS_SOURCED_COVARIATES`, `QVALS_ROW_GATED_COVARIATES`, `design_constants.ARM_FE_PREDICTORS`, `spatial_mapping.map_estimate_to_patch`, the four ContFrag products of `covariates/interactions.INTERACTION_FACTORS` and `LEGACY_PRODUCT_NAMES` |
| `analysis/constants.py` | `OUTCOME_TIME_SEMANTICS`, `BINS_PROBABILITY`, `BINS_DISTANCE_CM`, `BINS_HPD_CM`, `BINS_SPEED_CM_PER_SEC`, `DEFAULT_WINDOW_EVENT_TRIGGERED_SEC` |
| `analysis/` (others) | `decode_quality/quality_metrics.compute_non_local_event_context`, `detection/memoryless_sequence/encoding.run_encoding`, `event_table.observed_intervals`, `detector_comparison/nonlocal_comparison.left_out_seconds`, `event_definition/swr_source.artifact_run_of`, `classified_table.assert_drawn_class_matches_ripples`, `event_evidence/nonlocal_restriction.STORED_FIT_KEYS`, `event_properties/content_along_arms.log2_density_ratio`, `event_statistics.animal_signal_levels`, `triggered_analysis.animal_window_medians`, `triggering_events_in`, `TRIGGERING_EVENT_TYPES`, `event_tables/_common.strict_mean`, `trajectory.uncertainty_extra`, `replay_models/rate/event_history._LIST_TYPE` |
| `visualization/` | `figure_utilities`: `SLIDE_WIDTH`, `SLIDE_HEIGHT`, `PANEL_SINGLE_SQUARE`, `PANEL_SINGLE_TALL`, `PANEL_WIDE`, `PANEL_HALF`, the five `FIGURE_*_PANEL_*` sizes, `PAPER_PANEL_LABEL`, `figure_size_from_panels`, `validate_figure_quality`; `palettes`: `CONTFRAG_COLORS`, `build_arm_color_map`, `patch_grouped_arm_palette`, `_LEAF_ARMS` |
| elsewhere | `runs/cli.fit_figure_parser`, `tables/standardization.z_reference_path`, `tables/versions.VERSION_TRIPLE`, `tables/session_keys.session_key_frame`; the `hash_stop_id` keywords `brain_area` and `event_source`; the `cache_key` parameter of `prepare_data.behavioral_context_cache_path` and `load_behavioral_context` |

## One home for each scientific constant and rule, 2026-12-06

Each constant and rule below had more than one copy; one stayed, the others import it. Values and
results are unchanged. Paths are under `src/continuum_swr_replay/` unless they start with `scripts/`
or `tests/`. Branch `one-definition`.

| Old place | New place |
|---|---|
| `analysis/event_definition/nonlocal_event_rule.py`: `strict_overlap_matrix`, `positive_duration_interval_mask` | `intervals.py` |
| `tests/analysis/event_definition/test_event_detection.py::TestStrictOverlapMatrix` | `tests/test_intervals.py` |
| the containment test written in `classified_table.match_swr` and in `nonlocal_event_rule.classify_swr_overlap_geometry` | `intervals.strict_containment_matrix` |
| the strict overlap test written in `analysis/detector_comparison/overlap.overlap_pairs` and the open one in `scripts/figures/generate_figure02.py:example_windows` | `intervals.strict_overlap_matrix` |
| `analysis/event_properties/state_by_signal.STATE_THRESHOLD`, `analysis/event_definition/no_spike_periods.NO_SPIKE_THRESHOLD`, `analysis/event_evidence/participation.LOCAL_THRESHOLD` (a literal 0.8), the literal 0.8 of `scripts/figures/generate_figure02.py:example_windows` | `parameters.DEFAULT_NON_LOCAL_THRESHOLD`, the one probability above which the decoder is in a state |
| the literal 4.0 of `speed_threshold` in `analysis/detection/swr_detectors.DETECTOR_SETTINGS` (four detectors) and `CAREY_SETTINGS` | `parameters.DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC`, whose docstring now defines running (speed at or above it; a missing speed neither) |
| `1 / SAMPLING_FREQUENCY` written by hand in `analysis/event_definition/classified_table.py`, `analysis/event_properties/triggered_analysis.py` and `scripts/event_properties/measure_event_speed.py` | `parameters.DECODE_SAMPLE_S` (the same float) |
| `reported/behavior/rate.FIRST_SECOND`, `visualization/content_series_panels.FEW_EVENTS_S` | `analysis/replay_models/series_form.FIRST_SECOND` |
| `analysis/detection/artifacts/features.MADN_FACTOR`, `analysis/detection/ripple_tetrodes.MADN_SCALE`, the literal 1.4826 of `analysis/event_properties/class_or_continuum.robust_sd` | `analysis/shared_statistics.MAD_TO_SD` |
| `analysis/event_tables/retrospective_metrics._PATCH_TO_TRUNK_ARM` (a literal) | `data_loaders/constants.PATCH_TO_TRUNK_ARM`, derived from `TRACK_SEGMENT_TO_PATCH` |
| `visualization/series_figure_standards.rate_ratio`, and the inline `np.exp` of `reported/behavior/rate.py`'s rule-drop ends | `analysis/replay_models/series_readings.ratio_from_log`, which `as_ratio` calls for each of its three values |
| `analysis/behavior/design_constants.RATE_BIN_S` | `analysis/replay_models/series_form.RATE_BIN_S`, beside `HISTORY_AXIS_CONSTANT_S`, which is one bin |

## Run-record helpers of the retired families removed, 2026-12-06

Five functions of `runs/` served the model families retired on 2026-12-05 and had no caller:
`fit_provenance.matching_sidecar` and `remove_bundle` (a fit "bundle" and its contract),
`fit_provenance.load_per_sd_scale` (the per-SD units of a contrast table), `staleness.table_hashes`
and `staleness.stale_counts` (the records of a PFC bundle). The series write no bundle. Read them at
commit 6d2b7fa7a.

## Paths of one machine leave the code, 2026-12-06

- `analysis/regression/mgcv_data_sets.RSCRIPT` (a path under a home directory) is `find_rscript()`:
  `$CSR_MGCV_RSCRIPT`, else the `Rscript` on `PATH`. The scripts' `--rscript` defaults to it.
- `mgcv_data_sets.FIXTURE_DIR` (a `tests/` path inside the package) is defined by the two scripts that
  write there, `scripts/checks/compare_regression_to_mgcv.py` and `compare_interleaved_to_bam.py`.
- `scripts/checks/compare_regression_to_neurospatial.py` reads neurospatial's commit from the checkout
  the imported package lives in, not from a fixed folder.
- `scripts/checks/table_parity.py` no longer edits `sys.path`.

## The pinned runs get their own module, 2026-12-06

The twelve pins moved out of `paths.py` into `src/continuum_swr_replay/pinned_runs.py`, a foundation
module that imports nothing of the package: replacing a draft run by a final one is an edit there and
nowhere else. It is a Python module and not a configuration file on purpose: every summary records the
digest of the modules its build loads, so a changed pin marks the summaries that depend on it as stale.
`paths.py` keeps the functions that turn a pin into a folder (`rate_series_run_dir()`,
`series_heldout_dir()`, ...) and reads each pin when called, as `pinned_runs.<PIN>`; it does not re-export
them. A test patches a pin on `pinned_runs`. No value changed.

| Old place | New place |
|---|---|
| `paths.SWR_INVENTORY_RUN`, `paths.ARTIFACT_INTERVALS_RUN` | `pinned_runs.SWR_INVENTORY_RUN`, `pinned_runs.ARTIFACT_INTERVALS_RUN` |
| `paths.EVENT_FEATURES_RUN`, `paths.STATE_SPACE_FEATURES_RUN`, `paths.STATE_EVIDENCE_RUN`, `paths.MEMORYLESS_PILOT_RUN` | the same names in `pinned_runs` |
| `paths.RATE_SERIES_RUN`, `paths.CONTENT_SERIES_RUN`, `paths.MPFC_SERIES_RUN` | the same names in `pinned_runs` |
| `paths.RATE_SERIES_HELDOUT`, `paths.CONTENT_SERIES_HELDOUT`, `paths.MPFC_SERIES_HELDOUT` | the same names in `pinned_runs` |

## Modules that only check results got a `validation` subpackage, 2026-12-06

Branch `validation-package`. Nothing in the package outside a `validation` subpackage imports them
(`tests/repository/test_import_layering.py`, rule `validation_imported_only_by_validation`); the scripts under
`scripts/checks/` and the tests do.

| Old place | New place |
|---|---|
| `analysis/regression/reference_cases.py` | `analysis/regression/validation/reference_cases.py` |
| `analysis/regression/mgcv_data_sets.py` | `analysis/regression/validation/mgcv_data_sets.py` |
| `analysis/detection/memoryless_sequence/matlab_reference.py` | `analysis/detection/memoryless_sequence/validation/matlab_reference.py` |
| `tests/analysis/regression/test_mgcv_data_sets.py` | `tests/analysis/regression/validation/test_mgcv_data_sets.py` |
| `tests/analysis/detection/memoryless_sequence/test_matlab_reference.py` | `tests/analysis/detection/memoryless_sequence/validation/test_matlab_reference.py` |
| `analysis/replay_models/rate/validation_measures.py` (2026-12-06, branch `review-cleanup`) | `analysis/replay_models/rate/validation/measures.py` |
| `tests/analysis/replay_models/rate/test_validation_measures.py` | `tests/analysis/replay_models/rate/validation/test_measures.py` |

## The last private names other modules import became public, 2026-12-06

A name another module imports is public. These lost their underscore (same module, same body):
`event_tables/_common`: `EVENT_TABLE_BUILD_COLUMNS`, `EVENT_ARM_TABLE_BUILD_COLUMNS`,
`EVENT_SEQUENCE_TABLE_BUILD_COLUMNS`, `STOP_TABLE_BUILD_COLUMNS`, `prepare_dot`;
`event_tables/summaries.group_by_event`;
`regression/newton`: `Problem`, `Iteration`, `check_design_finite`, `fit_one`, `rounding_slack`;
`regression/likelihoods`: `mirrored`, `upper_pairs`;
`replay_models/content_cohort.missing_counts`;
`content_series_readings.share_tables`.

Names whose public spelling was taken (a keyword, or a parameter or local of that name in the module or in an
importer) got a name that says what the thing is:

| Old | New |
|---|---|
| `event_tables/_common._in_event_mask` | `complete_event_mask` |
| `regression/newton._factored` | `factor_is_finite` |
| `regression/newton._reach` | `column_reach` |
| `regression/newton._running_away` | `running_away_from_reach` |
| `regression/newton._fit` (read as `newton._fit`) | `fit_batch` |
| `regression/likelihoods._gram` | `weighted_gram` |
| `regression/reml._log_pdet` | `log_pseudo_determinant` |
| `regression/reml._rotate` | `rotate_by_eigenvectors` |
| `regression/reml._search` | `search_log_penalties` |
| `regression/interleaved._pass` | `coefficient_step_and_row_pass` |
| `replay_models/visit_cohort._counted` | `bins_and_events` |
| `runs/series_pieces._status` | `piece_status` |
| `replay_models/series_runner._SERIES_STAGES` | `SERIES_STAGES` |

`series_pieces._CURRENT` and `_DEVICE` stay private mutable state; `series_runner` reads them through
`series_pieces.current_piece()` and `device_record()`. Left as they are: `ripple_detection`'s `_valid_blocks`
and neurospatial's `_glm`, `_glm_numpy` (another library's private names, commented at the import), and
`mpfc_series._epoch_slices` (read by `mpfc_series_comparison`; the mPFC series' file).

## Stored classes that move, 2026-12-06

The series' stored cohorts and fits are pickles, which name each class by its module. From
2026-12-06 every reader of them reads through `runs/stored_objects.load`, which looks each stored
address up in `stored_objects.MOVED` (one class) and `MOVED_MODULES` (a whole module) first. A
commit that moves a class whose instances the pinned runs store adds its row there, and
`tests/runs/test_stored_addresses.py` fails without it; the classes the pinned runs name are listed
in `tests/runs/data/stored_addresses.json` (`scripts/checks/list_stored_classes.py`). The tables
are deleted at the next refit of the series. No class had moved then.

## The behavioral session cache leaves the table builder, 2026-12-06

`analysis/event_tables/prepare_data.py` built the canonical tables and also read the
behavioral session cache, so a reader tracing where the well visits came from landed in a
table builder. The functions moved whole; `prepare_data.py` keeps the build
(`build_session_tables`, `assemble_canonical_tables`, `standardize_event_arm`). The module
global `prepare_data.SESSION_CACHE_DIR`, which the table driver and the collinearity check
assigned, is gone: every reader takes `cache_dir`, which defaults to `session_cache_dir()`,
and those two scripts pass their `--behavior-cache-dir` down.

| Old module | New home |
|---|---|
| `analysis/event_tables/prepare_data.py`: `session_cache_dir`, `PORT_EXPERIENCE_CACHE_COLUMNS`, `OUTCOME_CLOCK_TRIAL_COLUMNS`, `behavioral_context_cache_path`, `_behavioral_cache_version_error`, `_read_cache_entry`, `_cache_entry_problem`, `load_behavioral_context`, `cached_port_experiences`, `session_cache_record`, `session_cache_staleness` | `session_cache.py` (new, a foundation module) |
| `analysis/event_tables/prepare_data.py`: `well_visit_times`, `time_mask_staleness` | `analysis/behavior/covariates/visit_intervals.py` (new) |
| `analysis/event_tables/prepare_data.SESSION_CACHE_DIR` (removed) | the `cache_dir` argument of each reader |
| `tests/analysis/event_tables/test_prepare_data_cache.py` (removed: moved) | `tests/test_session_cache.py` |

## The rate series' modules named by their role, 2026-12-06

In each series' folder (`analysis/replay_models/rate/`, `content/`, `mpfc/`) a file name says one
role: `models.py` (the columns, the term keys, the table of models), `fit.py`, `readings.py` (what
is read from one fit), `family.py` (the family's entry for the runner), `comparison.py` (the
held-out comparison), `checks.py`, `simulation.py`, `io.py`. The rate series' modules moved whole
(`git mv`); names and bodies are unchanged. `rate/visit_rate_statistics.py` keeps its name:
`statistics` is a standard-library module that a module of the package may not shadow
(`tests/repository/test_package_dir_shadows_no_stdlib.py`).

| Old module | New home |
|---|---|
| `analysis/replay_models/rate/rate_series_family.py` | `analysis/replay_models/rate/family.py` |
| `analysis/replay_models/rate/rate_series_comparison.py` | `analysis/replay_models/rate/comparison.py` |
| `analysis/replay_models/rate/series_checks.py` | `analysis/replay_models/rate/checks.py` |
| `analysis/replay_models/rate/simulated_response.py` | `analysis/replay_models/rate/simulation.py` |
| `analysis/replay_models/rate/series_io.py` | `analysis/replay_models/rate/io.py` |
| `tests/analysis/replay_models/rate/test_rate_series_comparison.py`, `test_rate_series_comparison_unchanged.py` | `test_comparison.py`, `test_comparison_unchanged.py` |
| `tests/analysis/replay_models/rate/test_series_checks.py`, `test_simulated_response.py`, `test_series_io.py` | `test_checks.py`, `test_simulation.py`, `test_io.py` |

`rate/visit_rate.py` was split along its section headers. Names and bodies are unchanged;
importers read the models as `rate_models` and the readings as `rate_readings`. The names
`visit_rate` re-exported from `series_form`, `visit_cohort` and `regression.terms` are re-exported
by `models.py`. `model_reads` stayed with the fit: it reads `RATE_FAMILY`. The fit, the family of a
fit and the counts along each curve's axis stay in `visit_rate.py`: the rate family's digest,
which each stored fit's header records, names `visit_rate.axis_counts`. `runs/stored_objects.MOVED`
maps the stored `visit_rate.SeriesModel` and `visit_rate.CohortRows`.

| Old module | New home |
|---|---|
| `rate/visit_rate.py`: the columns (`REW_X_VALUE`, `EVIDENCE`, `NEUTRAL_FILLED`, `WELLS`, `WELL_COLUMNS`, `BASELINE`), the term keys (`*_KEY`, `APPLIES`, `COUNT_AFTER`, `COUNT_TERMS`, `curve_applies`, `well_columns`, `well_terms`, `NotBuiltError`, `TERMS`), the table of models (`SeriesModel`, `BASE`, `SUPPLEMENTAL`, `MODELS`, `VARIANTS`, `ALL_MODELS`, `on_b4`), the curves' names (`*_TERM`, `COUNT_CURVE_TERMS`), `DERIVED_TIMING`, `timing_atoms`, `terms_of`, `model_terms`, `READ_SLOPES`, `build_visit_rate_design` | `rate/models.py` (new) |
| `rate/visit_rate.py`: `probe`, `reward_effect_rows`, `history_curve_rows`, `slope_readings`, `count_effect_rows` | `rate/readings.py` (new) |
| `rate/visit_rate.py`: `model_reads`, `axis_counts`, `SeriesFamily`, `RATE_FAMILY`, `model_rows`, `unit_rows`, `PreparedCohort`, `prepare_cohort`, `VisitRateFit`, `fit_visit_rate` | stay |

A digest stored with a run names objects by the addresses of the run's commit. From 2026-12-06 the
rate family's digest (`rate/io.family_digest`) reads each address through
`runs/stored_objects.stored_address`, the inverse of `MOVED`, so a move entered there does not
change the digest and `load_fit` still reads the pinned run's fits
(`tests/analysis/replay_models/rate/test_io.py` holds the pinned run's digests).

The fit side followed: `rate/visit_rate.py` moved whole to `rate/fit.py` (`git mv`; its test
`test_visit_rate.py` to `test_fit.py`), importers read it as `rate_fit` (`rate_fitting` in
`rate/family.py`, whose function `rate_fit` takes that name). The counts along each curve's axis
stay beside the fit, because `RATE_FAMILY` holds `axis_counts`. `runs/stored_objects.MOVED` maps
the stored `visit_rate.SeriesFamily`, `visit_rate.VisitRateFit` and `visit_rate.axis_counts` to
`rate.fit`, so the stored fits load and the family digest is unchanged.

| Old module | New home |
|---|---|
| `rate/visit_rate.py`: `model_reads`, `axis_counts`, `SeriesFamily`, `RATE_FAMILY`, `model_rows`, `unit_rows`, `PreparedCohort`, `prepare_cohort`, `VisitRateFit`, `fit_visit_rate` | `rate/fit.py` |

`rate/visit_rate_statistics.py` (the readings over units and over animals) moved whole to
`rate/summaries.py`, the scheme's name for it (`statistics` would shadow the standard library's
module), with its test (`test_visit_rate_statistics.py` to `test_summaries.py`).

| Old module | New home |
|---|---|
| `analysis/replay_models/rate/visit_rate_statistics.py` | `analysis/replay_models/rate/summaries.py` |

The two private names of `rate/models.py` that `rate/fit.py` imports became public (same module,
same body): `_model` is `model_spec` (the bare `model` is a parameter of the functions that call it),
`_require_weak_penalty` is `require_weak_penalty`.

| Old | New |
|---|---|
| `rate/models._model` | `rate/models.model_spec` |
| `rate/models._require_weak_penalty` | `rate/models.require_weak_penalty` |

## The content series' modules split and named by role, 2026-12-06

`content/content_series.py` (1,912 lines) held the columns, the term keys, the table of models, the
rows, the unit step, the counts along the curves' axes and the fit. It is cut along its section
headers into three modules that import in one order, `models` then `design` then `fit`; the
family's other modules lost the `content_series_` prefix. Functions and classes moved whole, names
and bodies unchanged. Two classes the pinned content run stores moved, with their rows in
`runs/stored_objects.MOVED`: `ContentModel` (to `models`) and `ContentSeriesFit` (to `fit`).
`content_series_statistics.py` became `summaries.py` (below): `statistics.py` is refused by
`tests/repository/test_package_dir_shadows_no_stdlib.py`.

| Old module | New home |
|---|---|
| `analysis/replay_models/content/content_series.py`: the columns, the term keys and the table of models: `ALL_MODELS`, `ARM_SESSION_KEY`, `ARRIVAL_KEY`, `BASE`, `BASELINE`, `BELIEF_SLOPES`, `CLOCK_CURVES`, `ContentModel`, `COUNT_CURVES`, `DRIFT_KEY`, `EVIDENCE_VISITED`, `EVIDENCE_VISITED_KEY`, `FAMILIARITY_KEY`, `HISTORY_KEY`, `LEAVING_KEY`, `LEN_KEY`, `LENGTH_ADJUSTED`, `length_adjusted`, `LOG_ARRIVAL`, `LOG_LEAVING`, `model_term_pairs`, `model_terms`, `MODELS`, `PATCH_SWITCH_KEY`, `PER_DAY`, `PREV_HAS`, `PREV_KEY`, `PREV_OTHER`, `PREV_OTHER_LAG`, `PREV_SELF`, `PREV_SELF_LAG`, `PREV_TERM_KEYS`, `PREVIOUS_EVENT_ADJUSTED`, `READ_SLOPES`, `RECENCY_KEY`, `REW_X_CUR_KEY`, `REWARD_EFFECT_KEY`, `ROLE_KEY`, `RULE_CHANGE_KEY`, `SUPPLEMENTAL`, `TERMS`, `UNCERT_VISITED`, `UNCERT_VISITED_SUFFIX`, `UNCERTAINTY_KEY`, `UNCERTAINTY_VISITED`, `UNCERTAINTY_VISITED_KEY`, `VALUE_KEY`, `VALUE_SMOOTH_KEY`, `VALUE_WITHIN_EVENT`, `VARIANTS`, `WITHIN_EVENT_SLOPES` | `analysis/replay_models/content/models.py` (with the module docstring) |
| `analysis/replay_models/content/content_series.py`: the rows, the unit step, the design and the counts along the curves' axes: `AXIS_COUNTS`, `axis_counts`, `build_content_design`, `event_columns`, `fitted_cohort`, `FittedCohort`, `previous_event_shares`, `RECENCY_GRID`, `recency_grid_cells`, `reference_arms`, `refuse_event_level_columns`, `REWARD_AXIS`, `unit_rows`, `VALUE_AXIS`, `value_within_event`, `with_previous_events`, `within_event_deviation` | `analysis/replay_models/content/design.py` |
| `analysis/replay_models/content/content_series.py`: the fit: `ContentSeriesFit`, `fit_content_series` | `analysis/replay_models/content/fit.py` |
| `content_series.ROLES`, `REFERENCE_ROLE`, `ARM_REWARD_LAGS`, `ARM_VISIT_LAGS`, `EVENT_END`, `EVENT_START`, `EVIDENCE_ARM`, `OTH_VISITED` and the other cohort columns read through it | `replay_models/content_cohort.py`, where they are defined (no longer re-exported) |
| `analysis/replay_models/content/content_series_family.py` | `analysis/replay_models/content/family.py` |
| `analysis/replay_models/content/content_series_comparison.py` | `analysis/replay_models/content/comparison.py` |
| `analysis/replay_models/content/content_series_checks.py` | `analysis/replay_models/content/checks.py` |
| `analysis/replay_models/content/content_series_simulation.py` | `analysis/replay_models/content/simulation.py` |
| `analysis/replay_models/content/content_series_noise.py` | `analysis/replay_models/content/noise.py` |
| `analysis/replay_models/content/content_series_readings.py` | `analysis/replay_models/content/readings.py` |
| `tests/analysis/replay_models/content/test_content_series.py` | `tests/analysis/replay_models/content/test_fit.py` |
| `tests/analysis/replay_models/content/test_content_series_rows.py` | `tests/analysis/replay_models/content/test_models.py` |
| `tests/analysis/replay_models/content/test_content_series_checks.py` | `tests/analysis/replay_models/content/test_checks.py` |
| `tests/analysis/replay_models/content/test_content_series_comparison.py` | `tests/analysis/replay_models/content/test_comparison.py` |
| `tests/analysis/replay_models/content/test_content_series_noise.py` | `tests/analysis/replay_models/content/test_noise.py` |
| `tests/analysis/replay_models/content/test_content_series_simulation.py` | `tests/analysis/replay_models/content/test_simulation.py` |
| `tests/analysis/replay_models/content/test_content_series_variants.py` | `tests/analysis/replay_models/content/test_variants.py` |
| `tests/analysis/replay_models/content/test_fitted_shares.py` | `tests/analysis/replay_models/content/test_readings.py` |

Follow-up the same day: the readings over units take the scheme's name, and the private names the
new modules read from each other became public (same module, same body).

| Old | New |
|---|---|
| `analysis/replay_models/content/content_series_statistics.py` | `analysis/replay_models/content/summaries.py` |
| `tests/analysis/replay_models/content/test_current_arm_clock_curves.py` | `tests/analysis/replay_models/content/test_summaries.py` |
| `content/models._model` (read by `design` and `fit`) | `content/models.model_spec` (`model` is taken: every caller's parameter) |
| `content/models._previous_event_columns` (read by `design`) | `content/models.previous_event_columns` |
| `content/models._length_product` (read by `design`) | `content/models.length_product` |

## The mPFC series' modules take the role names, 2026-12-06

The rate, content and mPFC series use one naming scheme: the same file name for the same role in
`analysis/replay_models/rate/`, `content/` and `mpfc/`, without the family prefix (the lead's decision,
2026-12-06). In `mpfc/`, `mpfc_series.py` is split along its section headers and the other modules lose
their prefix. No body changed. The pinned runs' pickles still load: `runs/stored_objects.MOVED` maps
`mpfc_series.MpfcModel`, `DayDesign`, `DaySearch` and `DayFit` to their new modules, and `MOVED_MODULES`
maps each module that moved whole. The readings over cells, days and animals are `summaries.py`, not
`statistics.py`, which would shadow the standard library
(`tests/repository/test_package_dir_shadows_no_stdlib.py`).

| Old module (`analysis/replay_models/mpfc/`) | New home |
|---|---|
| `mpfc_series.py`, from the top to `# --- A day made ready` (the axes and bases, the terms, the table of models) | `models.py` |
| `mpfc_series.py`, `# --- A day made ready` and `# --- The design of a day and model` | `design.py` |
| `mpfc_series.py`, `# --- The fit of a day and model` | `fit.py` |
| `mpfc_series.py`, `# --- The readings of one fit` | `readings.py` |
| `mpfc_series_family.py` | `family.py` |
| `mpfc_series_stages.py` | `stages.py` |
| `mpfc_series_comparison.py` | `comparison.py` |
| `mpfc_series_checks.py` | `checks.py` |
| `mpfc_series_simulation.py` | `simulation.py` |
| `mpfc_series_io.py` | `io.py` |
| `mpfc_series_statistics.py` | `summaries.py` |
| `mpfc_rows.py` | `rows.py` |
| `synthetic_days.py` | `validation/synthetic_days.py` |

Importers read the four modules of the split as `mpfc_models`, `mpfc_design`, `mpfc_fit` and
`mpfc_readings`; a module that moved whole keeps the alias each file gave it.

## The two detection-comparison reports leave the scripts, 2026-12-06

The two reports in `scripts/detector_comparison/` kept their tables and figures in the script. What
computes a table moved whole (name, signature and body unchanged) into a module of
`analysis/detector_comparison/`, with the tables' and figures' captions; what draws moved into
`visualization/`. The scripts keep their names and command lines: they read the run, call the two
modules and write the tables, figures, `report.md` and `captions.md` (`write_report`, `main`,
`PRODUCED_BY`, `FIGURE_ROOT`, `REPORT_DIR`, and the event features report's `BOUNDARY_TABLES`). The
two reports' quantile tables keep their own functions: the event features report's `distribution`
and the inventory report's `_distribution`, now in two modules. Paths are under
`src/continuum_swr_replay/` unless they start with `scripts/` or `tests/`. Branch `report-modules`.

| Old place | New place |
|---|---|
| `scripts/detector_comparison/report_event_features.py`: `SESSION`, `POPULATION`, `SESSION_PAIRS`, `FEATURE_GROUPS`, `DERIVED_FEATURES`, `SPIKES_PER_ROW_BINS`, `SPIKES_PER_ROW_LABELS`, `LABELED_FEATURES`, `MISSING_FEATURES`, `UNSCORABLE_REASONS`, `UNKNOWN_REASONS`, `REJECTION_COUNTS`, `REJECTION_FLAGS`, `DISAGREEMENTS`, `COMPOSITION`, `COHORT_COUNTS`, `CONTEXT_CATEGORIES`, `COMPARATOR_COUNTS`, `EVIDENCE_COLUMNS`, `REJECTION_STAGE_COUNTS`, `REJECTION_REASON_COUNTS`, `REJECTION_SUMS`, `TABLE_CAPTIONS`, `FIGURE_CAPTIONS` (and the private caption pieces), `distribution`, `epoch_status`, `context_by_session`, `feature_tables`, `missing_by_session`, `never_missing`, `with_spikes_per_row`, `evidence_coverage_by_session`, `rejection_by_session`, `rejection_by_animal`, `memoryless_cohort_by_session`, `comparator_only_events`, `comparator_only_table`, `stratum_labels`, `report_tables` (and their private helpers) | `analysis/detector_comparison/feature_report.py` |
| `scripts/detector_comparison/report_event_features.py`: `DISTRIBUTION_FEATURES`, `DECODER_PAIRS`, `draw_figures` (and its private helpers `_subplots`, `_footnote`, `_no_data`, `_detectors_of`, `_stacked`, `_evidence_by`) | `visualization/feature_report_figures.py` |
| `scripts/detector_comparison/report_inventory_comparison.py`: `SESSION`, `AGREEMENTS`, `TABLE_CAPTIONS`, `FIGURE_CAPTIONS` (and the private caption pieces), `epoch_status`, `_distribution`, `COVERED_FRACTIONS`, `MATCH_IOU`, `MATCH_STRENGTH_COUNTS`, `oriented_pairs`, `match_strength_by_session`, `match_strength_by_animal`, `swr_matrix_by_animal`, `matrix_population`, `paired_labels_by_session`, `definition_disagreement_by_session`, `LABEL_SUMS`, `labels_by_animal`, `report_tables` (and their private helpers) | `analysis/detector_comparison/inventory_report.py` |
| `scripts/detector_comparison/report_inventory_comparison.py`: `draw_figures` (and its private helpers `_footnote`, `_log_bins`, `_clipped`, `_heatmap_panels`) | `visualization/inventory_report_figures.py` |
| `tests/scripts/detector_comparison/test_report_event_features.py`, every test but the report written from a run on disk | `tests/analysis/detector_comparison/test_feature_report.py` |
| `tests/scripts/detector_comparison/test_report_inventory_comparison.py`, the tests of the tables (pools, label tables, pending marks, match strength) | `tests/analysis/detector_comparison/test_inventory_report.py` |

## One distribution for both detection-comparison reports, 2026-12-06

The lead's decision: the two reports take a column's distribution per group with one function, the grouped one.
`analysis/detector_comparison/feature_report.distribution` moved, body unchanged, to
`analysis/detector_comparison/report_inputs.distribution`, beside `QUANTILES`; `inventory_report._distribution`, which
took the quantiles one group at a time, was removed, and its four calls call the shared function. The one output that
changes is the sign of a zero quantile in the inventory report's `boundary_offsets_by_session.csv` and
`boundary_offsets_by_animal.csv` ("0" against "-0"; the tables are equal as numbers). The test comparing the grouped
function with a per-group computation moved to `tests/analysis/detector_comparison/test_report_inputs.py`, with the
removed body as its local reference, `per_group_distribution`. Branch `one-distribution`.

| Old place | New place |
|---|---|
| `analysis/detector_comparison/feature_report.distribution` | `analysis/detector_comparison/report_inputs.distribution` |
| `analysis/detector_comparison/inventory_report._distribution` | removed (calls `report_inputs.distribution`) |
| `tests/analysis/detector_comparison/test_feature_report.py::test_the_distribution_reads_the_inventory_reports_quantiles` | `tests/analysis/detector_comparison/test_report_inputs.py::test_the_distribution_is_the_per_group_definition` |

## The shared fitter's terms and REML modules split by role, 2026-12-06

`analysis/regression/terms.py` (2,283 lines) held what a term is (the specifications a model
table is written with) and how a design is built from terms and rows. It is cut in two that
import in one order, `terms` then `design`: `terms.py` keeps the term specifications, their
names and the columns they read; the new `design.py` holds the bases, columns, constraints,
penalty blocks, standardization, copies, the design check and the design object. Functions and
classes moved whole, names and bodies unchanged. Four classes the pinned runs store moved, with
their rows in `runs/stored_objects.MOVED`: `Design`, `DesignTerm`, `Standardization` and
`_Built`. `terms.py` no longer imports JAX. `regression.sessions` imports `SessionKey` from
`tables.session_keys`, its home, not through `terms`, which no longer exports it.

| Old module | New home |
|---|---|
| `analysis/regression/terms.py`: `INTERCEPT`, `Penalty`, `_check_penalty`, `log_penalty_from_prior_sd`, `Category`, `_by_levels`, `Smooth`, `LinearFunctional`, `SmoothSum`, `Slope`, `Offset`, `Term`, `_reads`, `term_reads`, `_coded`, `term_name`, `design_names`, `with_penalty` | stay (with the module docstring's terms and names) |
| `analysis/regression/terms.py`: `SMALLEST_COLUMN_SIZE`, `copy_name`, `Standardization`, `standardization`, `Kind`, `_MEASURED`, `DesignTerm`, `_Built`, `_column_digest`, `DesignCache`, `_summed_basis`, `_Levels`, `_level_index`, `smooth_basis`, `_build_term`, `_build_category`, `_build_lag`, `_build_smooth`, `_build_slope`, `_identity`, `_covariate_scales`, `_finite`, `_column_sizes`, `_small_terms`, `_below_smallest`, `_check_order`, `SessionDesign`, `LinearPredictor`, `Design`, `UnitFitRefused`, `ColumnsTooSmall`, `_refuse_small`, `build_design` | `analysis/regression/design.py` (new; with the module docstring's design, standardization, design check, baselines and day copies) |
| `tests/analysis/regression/test_terms.py`: the tests of the design (35) | `tests/analysis/regression/test_design.py` |
| `tests/analysis/regression/test_terms.py`: the tests of the term specifications alone (7) | stay |

The two private names of `terms.py` that `design.py` reads became public (same module, same
body); the bare names are taken (`reads` is a `DesignTerm` property and a common local).

| Old | New |
|---|---|
| `regression/terms._coded` | `regression/terms.coded_levels` |
| `regression/terms._reads` | `regression/terms.columns_read` |

`analysis/regression/reml.py` (2,380 lines) held the REML score of a fit at given penalties and the
search over the penalties. It is cut in two that import in one order, `reml` then `penalty_search`:
`reml.py` keeps the penalty algebra, the session made ready, the score with its derivatives and the
pooled score; the new `penalty_search.py` holds the grid start, the Newton search on the log
penalties, the screen and the sessions set aside, their refits, the search's records and the
entries `select_penalties`, `refine_penalties` and `fit_at_penalties`. `fit_at_penalties` and
`refit_session` sit on both sides (each fits at given penalties, but returns or records the search's
result) and went to the later side. `response_search.py`, the entry of the many-responses search,
is not a copy of it: it imports `grid_start`, `HeldEvaluator`, `held_blocks` and
`search_log_penalties` from `penalty_search`. The one class of `reml` the pinned runs store,
`PenaltyBlock`, stays, so `runs/stored_objects.MOVED` has no row for this move.

| Old module | New home |
|---|---|
| `analysis/regression/reml.py`: `_LOG_2PI`, `FreeDirection`, `_directions`, `PenaltyBlock`, `SessionData`, `RemlScore`, `PooledScore`, `in_null_space`, `check_blocks`, `assemble_penalty`, `penalty_stack`, `summed`, `free_basis`, `log_pseudo_determinant`, `_eigenbasis`, `rotate_by_eigenvectors`, `rotate_both`, `null_dimension`, `coefficient_derivatives`, `block_masks`, `_inverse_and_edf`, `laplace_summary`, `_fixed_penalty_summary`, `_require_factored`, `_laplace_derivatives`, `_profiled_gaussian`, `reml_and_derivatives`, `_PreparedSession`, `_read_only`, `_prepared`, `_score_of`, `ranks`, `_label`, `_check_active`, `positions`, `_embed`, `_session_score`, `_labeled_score`, `_pooled_failure`, `_failure`, `pooled_reml`, `_pooled_reml`, `named_coordinates` | stay |
| `analysis/regression/reml.py`: `PenaltySearchNotConverged`, `SetAsideSession`, `PenaltySearch`, `PooledFit`, `_Evaluator`, `HeldEvaluator`, `_grid`, `grid_start`, `_free`, `_term_scale`, `_Curvature`, `_try_step`, `search_log_penalties`, `_probe`, `_not_converged`, `at_boundary`, `_screen`, `_unidentified_text`, `RefitEnd`, `SessionRefit`, `ALONG_THE_INTERCEPT`, `_intercepts`, `refit_session`, `_refit_set_aside`, `_pooled_fit`, `by_status`, `held_blocks`, `_screened_search`, `refine_penalties`, `select_penalties`, `fit_at_penalties` | `analysis/regression/penalty_search.py` (new) |
| `tests/analysis/regression/test_reml.py`: the tests of the search (43) | `tests/analysis/regression/test_penalty_search.py` |
| `tests/analysis/regression/test_reml.py`: the tests of the score (26) | stay |

The private names of `reml.py` that `penalty_search.py` reads became public (same module, same
body); a bare name was taken where it is a common local (`label`, `failure`) or another function's
(`pooled_reml`).

| Old | New |
|---|---|
| `regression/reml._label` | `regression/reml.session_label` |
| `regression/reml._check_active` | `regression/reml.check_active` |
| `regression/reml._failure` | `regression/reml.session_failure` |
| `regression/reml._pooled_failure` | `regression/reml.pooled_failure` |
| `regression/reml._labeled_score` | `regression/reml.labeled_score` |
| `regression/reml._pooled_reml` | `regression/reml.pooled_reml_at_indices` |

## The readers of stored outputs leave the summary builders, 2026-12-06

`reported/` is the package of summary builders: a builder names and describes values. The
readers of stored outputs and the checks of them (where an output is, why it is stale, what a
figure refuses) moved out of it, to the foundation when they need no `analysis/` import and
beside the analysis that owns the stored output when they do, so that the figures read
stored outputs without importing the builders. Bodies unchanged. Paths are under
`src/continuum_swr_replay/`.

| Old | New |
|---|---|
| `reported/values.rel`, `_shown`, `file_record`, `files_record` | `runs/io.py` (beside `sha256_file` and `files_sha256`) |
| `tests/reported/test_reported_values.py`: the two tests of `file_record` and `files_record` | `tests/runs/test_io.py` |
| `reported/inputs.EventsInputs`, `default_inputs` | `paths.py` (`reported/events` still offers `default_inputs` to `scripts/reported/summarize.py`, as every builder package does) |
| `reported/inputs.input_staleness`, `event_table_staleness`, `run_staleness` | `runs/staleness.py` |
| `reported/inputs.require_fold_fit`, `HeldoutRestriction`, `restriction_inputs_note`, `restriction_input_staleness`, `HELDOUT_EVENTS_RERUN`, `HELDOUT_RESTRICTION_RERUN`, `heldout_restriction_refusal`, `read_heldout_restriction`, `read_figure_restriction` | `analysis/event_evidence/heldout_runs.py` |
| `reported/inputs.participation_staleness` | `analysis/event_evidence/participation.py` |
| `reported/inputs.panel_refusal` | `visualization/draft_inputs.py` |
| `reported/inputs.EXAMPLE_SESSION_RERUN`, `ExampleSessionNotCurrent`, `read_example_session`, `EXAMPLE_POSITION_COLUMNS`, `read_example_decode` | `analysis/detector_comparison/example_session.py` (new; it reads the decode through `inventory_run.decode_path`) |
| `reported/events/content._MASS_PLACE`, `_content_mass_rows`, `_mass_by_place`, `_mass_by_event`, `_mass_by_patch`, `content_mass_along_arms`, `content_mass_tables`, `with_event_start_end`, `content_along_arms_bins` | `analysis/event_properties/content_runs.py` (new) |
| `tests/reported/events/test_reported_events_staleness.py`: the test that every input is under the data root | `tests/test_paths.py` |
| `tests/reported/events/test_reported_events_staleness.py`: the three tests of `event_table_staleness` | `tests/runs/test_staleness.py` |
| `tests/reported/events/test_reported_events_staleness.py`: the three tests of the held-out event run's reader | `tests/analysis/event_evidence/test_heldout_runs.py` (new) |
| `tests/reported/events/test_events_summary_subset.py`: the four tests of the content runs' readers | `tests/analysis/event_properties/test_content_runs.py` (new) |

The same day `time_mask_staleness` moved beside `subset_staleness`, which made the last
readers movable, and `reported/inputs.py` was removed:

| Old | New |
|---|---|
| `analysis/behavior/covariates/visit_intervals.time_mask_staleness` | `analysis/event_definition/cohort_selection.py` |
| `reported/inputs.checked_reference`, `read_checked`, `read_trigger_windows`, `read_gamma_trigger_windows` | `analysis/event_properties/epoch_measurements.py` (new) |
| `reported/inputs.output_staleness` | `analysis/event_definition/cohort_selection.py` (beside `subset_staleness` and `time_mask_staleness`, two of its three parts; the third, `runs.staleness.event_table_staleness`, is in the foundation) |
| `reported/inputs.py` (removed: emptied) | |
| `tests/reported/test_reported_inputs_draft.py` | `tests/analysis/event_properties/test_epoch_measurements.py` |
| `tests/reported/events/test_reported_events_staleness.py`: the test of `output_staleness`'s order | `tests/analysis/event_definition/test_cohort_selection.py` |

## The runners' manifest loop in one place, 2026-12-06

An outside review found the per-epoch runners repeating one skeleton. Four runners that keep one `manifest.json` of
per-epoch records (`scripts/detection/run_swr_detection.py`, `run_carey_detection.py`, `run_artifact_detection.py`,
`scripts/detector_comparison/run_event_features.py`) each held the same 40 to 50 lines, from the epochs to redo to the
exit, and `scripts/detector_comparison/run_inventory_comparison.py` the same record loop, serial. The loop is now
`runs/batch.py`'s `run_epochs_on_cluster` (the epochs to redo, the first write, the tasks on the cluster) and
`record_epochs` (each record kept, printed and written as it arrives, then the exit naming the failed epochs). What
differed is an argument: each runner passes its rule of what fails the run (a `"failed"` status for the SWR, Carey and
artifact runners, whose SWR `"partial"` epoch passes; any status but `"ok"` for the event features and the inventory
comparison), its log tag and its dask key prefix. The manifests, the files written, the printed lines, the exit codes
and the command lines are unchanged. Branch `runner-skeletons`.

| Old place | New place |
|---|---|
| the record loop of `run` in `run_swr_detection.py`, `run_carey_detection.py`, `run_artifact_detection.py`, `run_event_features.py` | `runs.batch.run_epochs_on_cluster` |
| the record loop of `run_inventory_comparison.run` | `runs.batch.record_epochs` |

## One rule for a failed epoch in every per-epoch runner, 2026-12-06

The lead's decision on the questions of the runner survey. Behavior changes on purpose; each change has a test that
failed before it. Branch `runner-rules`.

- **What fails a run.** A record that is not `ok` (`runs.batch.not_ok`, the default of `record_epochs` and
  `run_epochs_on_cluster`). The SWR, Carey and artifact detectors keep their exception, a `partial` record passes,
  stated once in `runs.batch.failed_detection`. `run_state_evidence.py` now fails on a `skipped` record (an analyzed
  epoch missing a decode file), which passed before.
- **A failed epoch does not stop the run.** `runs.per_epoch_run.attempt` records an epoch that raises; the other
  epochs run; the manifest is written with the failed epochs' records, in a new `failed` field (only present when an
  epoch failed), and `n_epochs`/`epochs` count the written epochs; then `exit_if_failed` exits with
  `N epochs failed: ...`. This applies to the runners that aborted on the first error: `measure_event_speed.py`,
  `measure_event_start_and_rest_theta.py`, `measure_content_along_arms.py`, `measure_content_mass_along_arms.py`,
  `measure_ripple_class_structure.py measure` (no manifest), `analysis/event_tables/epoch_counts_run.run` (five
  counts runners), `measure_brain_state_reference.py`, `sweep_event_rule.py`, `measure_exposure_in_well_visits.py`,
  `measure_decoder_quality.py`. When every epoch fails there is nothing to write, and the run exits.
- **Exit code.** `measure_event_gamma.py` and `analyze_event_spike_evidence.py` exit with an error naming the failed
  epochs (they exited 0).
- **Unknown epochs.** `measure_event_gamma.py --epoch-id`, `run_state_evidence.py --epochs`,
  `analyze_event_spike_evidence.py --epoch-identifier(s)` and `measure_decoder_quality.py --epochs` refuse an epoch the
  register does not analyze, before anything runs, with `runs.io.requested_analyzed`'s message.
- **Removal.** A run with a failed epoch removes no file: `per_event_run.gather` removes only when every analyzed epoch
  has an `ok` record; the five per-epoch table writers and `measure_event_gamma.py` only when no epoch failed.

| Old place | New place |
|---|---|
| `lambda record: record["status"] == "failed"` in three detection runners | `runs.batch.failed_detection` |
| `lambda record: record["status"] != "ok"` in two detector-comparison runners | `runs.batch.not_ok` (the default) |
| (new) | `runs.per_epoch_run.attempt`, `sort_attempts`, `write_measured`, `exit_if_failed` |

## The repository's checkout found at call time, 2026-12-06

An outside review found that `paths.ROOT_DIR` was the package file's third parent, so a
non-editable install (a wheel in `site-packages`) pointed the summaries, the macros, the
manuscript, the figures, the default data root and every recorded checkout inside
`site-packages`. The checkout is now `paths.repository_root()`, read when called
(`$CSR_REPOSITORY_ROOT`, else the checkout holding the package's `src/`, else the
checkout the working directory is in), and every path derived from it is a function. The
constants are removed, with no alias. `paths.default_inputs` reads its two pins as
`pinned_runs.<PIN>` when called. Branch `repo-root`.

| Old | New |
|---|---|
| `paths.ROOT_DIR`, `parameters.ROOT_DIR` (removed) | `paths.repository_root()` |
| `paths.SUMMARY_DIR` (removed) | `paths.summary_dir()` |
| `paths.TEX_PATH` (removed) | `paths.reported_values_tex()` |
| `paths.MANUSCRIPT` (removed) | `paths.manuscript_path()` |
| `parameters.FIGURE_DIR` (removed) | `paths.figure_dir()` |
| `runs.series_pieces.REPO` (removed) | `paths.repository_root()` (`code_state(repo=None)` reads it) |
| `runs.fit_provenance._REPO_ROOT` (the package file's third parent) | `paths.repository_root()`, still read at import |
| `reported.literature.SURVEY_PATH`, `TABLE_PATH` (removed) | `reported.literature.survey_csv()`, `survey_table_tex()` |
| `emit_reported_values.CHANGES_PATH`, `QUESTIONS_PATH`, `DOC_ROOTS` (removed) | computed in `main`; `doc_roots()` |
| `report_event_features.FIGURE_ROOT`, `report_inventory_comparison.FIGURE_ROOT` (removed) | `report_figure_root()` in each |

## The mgcv comparison's computation in the package, 2026-12-06

An outside review named `scripts/checks/compare_mpfc_series_to_mgcv.py` (1,000 lines) as a check script that held
library code. What it computes is now `analysis/replay_models/mpfc/validation/mgcv_comparison.py` (the synthetic day, our
fits, the export of the design for R, the agreement of the two sides, and their constants), next to the shared fitter's
`regression/validation/mgcv_data_sets.py`. The script (211 lines) keeps `main`, the printing, `run_mgcv` (the call of
`Rscript`, with `compare_mpfc_series_to_mgcv.R` beside it) and the writing of the fixture. Function bodies are
unchanged; the comparison's printed tables and the fixture it writes are the same before and after. Branch
`mpfc-mgcv-module`.

| Old place | New place |
|---|---|
| `make_day`, `pieces`, `fit_ours`, `one_cell`, `fixed_log_penalties`, `readings`, `linear_predictor`, `deviance`, `scores_at`, `block_names`, `export`, `setup`, `null_checks`, `jobs_of`, `job_id`, `line_points`, `fixed_agreement`, `reml_agreement`, `pooled_lines`, `stacked_agreement`, `curvature`, `mgcv_log_penalties`, `fixture`, `worse` and the constants (`SEED`, `MODELS`, ...) in `scripts/checks/compare_mpfc_series_to_mgcv.py` | `analysis/replay_models/mpfc/validation/mgcv_comparison.py` |

## Second jobs leave the modules named for the first, 2026-12-06

A review found modules holding a second job that a different set of importers uses, in a
file named for the first. Each moved whole to a module named for it, bodies unchanged, every
importer updated, the tests moved with the code by whole test functions. Branch
`named-seams`. Paths are under `src/continuum_swr_replay/`.

The cross-validation folds of an epoch's decode, which the held-out tetrode score and the
restriction decoders both refit their encodings on:

| Old | New |
|---|---|
| `analysis/event_evidence/tetrode_holdout.TRIAL_MARGIN_S`, `fold_blocks`, `TRIAL_DESIGN`, `fold_settings`, `epoch_folds`, `margin_in_bins`, `fold_training_masks`, `check_no_fold_leakage`, `animal_place_bins`, `place_sampling` | `analysis/event_evidence/epoch_folds.py` (new; it does not import `tetrode_holdout`) |
| `tests/analysis/event_evidence/test_tetrode_holdout.py`: the eleven tests of the folds and their two helpers | `tests/analysis/event_evidence/test_epoch_folds.py` (new) |

The restriction decoders' model and contrast names and the sums of a run's table, which the
readers of a restriction run and the events summary use without the scores' JAX code:

| Old | New |
|---|---|
| `analysis/event_evidence/nonlocal_restriction.MODELS`, `SWR_ALLOWED`, `ALL_MODELS`, `FAMILY_SUFFIX`, `score_columns`, `SCORE_COLUMNS`, `table_models`, `table_score_columns`, `CONTRASTS`, `SWR_ALLOWED_CONTRASTS`, `ALL_CONTRASTS`, `table_contrasts`, `IMMOBILE_IN_SWR`, `IMMOBILE_OUTSIDE_SWR`, `CATEGORIES`, `FIT`, `restriction_sums`, `share_outside_swr`, `ratio_or_nan` | `analysis/event_evidence/restriction_contrasts.py` (new; it imports neither JAX nor `non_local_detector`) |
| `tests/analysis/event_evidence/test_nonlocal_restriction.py`: the eight tests of the sums and the score columns, with their table | `tests/analysis/event_evidence/test_restriction_contrasts.py` (new) |

The observed cells of the visit clocks, which the plain tables of both series read and no
fitted reading uses:

| Old | New |
|---|---|
| `analysis/replay_models/series_readings.cells_over_animals`, `interval_columns`, `animals_without`, and the section "The observed cells of the visit clocks (nothing fitted)": `MIN_AT_RISK_S`, `OBSERVED_STATES`, `OPEN_ENDED_CELL`, `AXES`, `NO_AT_RISK_TIME_IN_CELL`, `no_rate_reasons`, `with_rates`, `axis_cells`, `bin_cells`, `cell_totals` | `analysis/replay_models/observed_cells.py` (new; no fitted reading uses them, so neither module imports the other) |

The options and the start of the many-responses penalty search, which `fit_responses` never
calls. They could not join `response_search.py`: it imports `per_response.py` and
`interleaved.py`, which use them, so they are a module of their own between `responses.py`
and the searches:

| Old | New |
|---|---|
| `analysis/regression/responses.SCREEN_CONTINUATION_ROUNDS`, `INITIAL_START`, `NESTED_SEARCH`, `INTERLEAVED_SEARCH`, `POOLED_CHOICE`, `PER_RESPONSE_CHOICE`, `INITIAL_SHARE`, `INITIAL_MAX_SCALINGS`, `weighted_diagonals`, `_intercept_weights`, `initial_penalties`, `initial_from_diagonal`, `grid_responses`, `_in_null_space`, `screen`, `continued`, `sorted_by_fit`, `pooled_result` | `analysis/regression/response_start.py` (new; it imports `responses.py`, which does not import it) |

The look-up of a series run's folders, which five figure scripts import alone:

| Old | New |
|---|---|
| `analysis/replay_models/series_comparison.only_heldout_dir`, `series_run` | `analysis/replay_models/series_run_reader.py` (the one reader of a series run, which already named `only_heldout_dir`; it imports `series_comparison`, not the reverse) |

The tests of the events summary's builders, one file per builder module (by whole test
functions; the same 51 tests):

| Old | New |
|---|---|
| `tests/reported/events/test_reported_events_values.py` (removed: emptied) | `tests/reported/events/test_<module>.py` for `class_structure`, `cohort`, `content`, `decoder`, `detectors`, `properties`, `restriction`, `signals`, `spike_evidence`, `tetrode_holdout` and `validation` (the two tests of `common`'s tags with another builder's are in that builder's file; the test of two builders' pending keys is in `test_signals.py`) |
| its helpers that more than one file reads (`NAN`, `_by_key`, `_numbers`, `_events`, `_signal_tables`, `_property_events`, `_state_calibration`, `step_fits`, `_restriction_windows`, `_immobile_time_sums`, `_swr_allowed_inputs`) | `tests/support/_events_values.py` (new) |

## The decoder-validation figure retired into Figure S2, 2026-12-06

The decoder-validation figure was the supplement of no main figure (convention 11) and was not in the
manuscript. Four of its five panels were already drawn elsewhere from stored outputs: the non-local
probability over immobile time (S2c), the decoding error against Local probability (S2d), the event
durations (Figure 3a) and the traces around event starts (Figure 2g and S2k). The fifth, the decoder's
state fractions while the animal moves and while it is still, is now Figure S2e, a dot per animal from the
decoder-quality run's sessions (`quality_metrics.animal_state_fractions`), and S2's later panels moved one
letter on (e to m became f to n). The lead approved it on 2026-12-06. Branch `supp-figure02-state-fractions`.

| Old place | New place |
|---|---|
| `scripts/figures/generate_supp_decoder_validation.py` (removed: retired) | panel e of `scripts/figures/generate_supp_figure02.py` |
| `visualization/figure_panels.py` (removed: only that script called it) | `draw_state_fractions` in `generate_supp_figure02.py`; the other three panels have no successor |
| `tests/visualization/test_excluded_time_plots.py` (removed: its panels are gone) | `tests/scripts/figures/test_generate_supp_figure02.py` |
| `analysis/constants.BINS_DURATION_MS` (removed: only `figure_panels.py` read it) | |
| the figure `decoder_validation` of `reported/questions.py` | `S2e` (the moving and the immobile state fractions) |
| `nonlocal_events.load_data_over_time`, `quality_metrics.calibration_curve_statistics`, `triggered_analysis.compute_triggered_average_curves`, `event_analysis.get_event_durations_ms` (removed, with their tests: only the retired figure called them; the lead, 2026-12-06) | a frame is read with `analyzed_time.read_dot_with_swr_source`; the stored statistics are `quality_metrics.animal_distance_by_local_probability` and `triggered_analysis.stored_triggered_curves` |

## The spike-evidence runner in Python, 2026-12-06

The shell loop over epochs became the script's batch mode (`--jobs N`), with the same
per-epoch outputs, `.partial/` folder, skip rule and logs, and a manifest gathered from
per-epoch records:

| Old | New |
|---|---|
| `scripts/event_evidence/run_event_spike_evidence.sh NJOBS` (removed) | `scripts/event_evidence/analyze_event_spike_evidence.py --all --jobs NJOBS` |
| `tests/scripts/event_evidence/test_run_event_spike_evidence_launcher.py` (removed) | the batch's tests in `tests/scripts/event_evidence/test_analyze_event_spike_evidence.py` |

## The event features report removed, 2026-12-06

The event features report wrote tables and a `report.md` into `<event features run>/report/` and
diagnostic figures into `paper/figures/event_features/<run id>/`. Nothing in the paper reads any of
it: no module imported the report's code, and no summary, figure or script read a file it wrote. The
lead removed it on 2026-12-06 ("nothing in the paper reads it"). The run stays:
`run_event_features.py` and its per-epoch tables, which the events summary and the figures read, are
unchanged. The removed code is in the git history before `c8c33c56a`.

| Old | New |
|---|---|
| `scripts/detector_comparison/report_event_features.py` (removed) | |
| `analysis/detector_comparison/feature_report.py` (removed) | |
| `visualization/feature_report_figures.py` (removed) | |
| `tests/analysis/detector_comparison/test_feature_report.py`, `tests/scripts/detector_comparison/test_report_event_features.py` (removed) | |
| `feature_run.read_inputs`, `feature_run.CANDIDATE_COLUMNS` (removed: only the report read them) | |
| `populations.event_populations`, `populations.without_baseline_rows`, `populations.BASELINE` (removed: only the report used them) | |

## The inventory comparison report writes tables only, 2026-12-06

The inventory comparison report drew five diagnostic figures into
`paper/figures/inventory_comparison/<run id>/` with a `captions.md`, and listed them in a "Figures"
section of `report.md`. No paper figure or summary read them. The lead removed the reports' figures on
2026-12-06. The report writes the same tables and the same `report.md`, less that section; the events
summary and Figure S2 still read its `directional_by_animal.csv`. The removed code is in the git history
before `c8c33c56a`.

| Old | New |
|---|---|
| `visualization/inventory_report_figures.py` (removed) | |
| `inventory_report.FIGURE_CAPTIONS` (removed) | |
| `report_inventory_comparison.report_figure_root` (removed); `write_report(run_dir, figure_root)` | `write_report(run_dir)`, which returns the tables written |
| `report_inputs.label` (removed: only the figures used it) | |

## The pilot-checks mark leaves the inventory comparison report, 2026-12-06

The report marked every row with a memoryless or memoryless_criteria inventory "pending the Phase 2
pilot checks" in a `pending` column, and closed every caption and `report.md` with a sentence saying
so. The lead dropped those checks on 2026-10-28 and the mark on 2026-12-06. No other reason filled the
column, so it leaves every table; every other column is unchanged. No reader of the report's tables
read the column (`nonlocal_comparison.read_comparison` and `agreement_matrix.read_directional` read
`n_eligible` and `n_matched`), so a report stored before today, which still holds it, reads the same.

| Old | New |
|---|---|
| `report_inputs.PENDING`, `PENDING_DETECTORS`, `PENDING_SENTENCE`, `with_pending` (removed) | |
| `report_inputs.caption_with_pending` (removed) | the captions in `inventory_report.TABLE_CAPTIONS`, joined as written |
| the `pending` column of every report table (removed) | |

## The inventory comparison report's tables by question, 2026-12-06

The lead asked to keep all 18 tables and organize them better. No file is renamed or moved and no
table's content changes. `report.md` opens with an index of the tables in seven groups, by the question
each answers, with who reads each, and lists the tables' sections in that order (they were in build
order). The groups are one structure, `inventory_report.REPORT_GROUPS`, from which the index and
`TABLE_CAPTIONS`' order are made. `epoch_status` moved below the other table functions, body unchanged.

## Figures 3 and 4: a figure for each respect (2026-12-06)

The lead gave each of the four respects in which the text compares SWR and no-SWR
events one figure: what a single event is (Figure 3), when the events occur in a
visit (Figure 4), the rules of content (Figure 5), from one event to the next
(Figure 6). No panel's drawing changed; the panels were moved and relettered.

| Old | New |
|---|---|
| Figure 3e to h (`scripts/figures/generate_figure03.py`: `read_rate_inputs`, `RATE_TABLES`, `DATA_ROW`, `MODEL_ROW`, `JOINED`, `panel_axes`, `--rate-run-dir`, `--rates-dir`) | Figure 4a to d (`scripts/figures/generate_figure04.py`, the same names; `G_H_GAP` is `C_D_GAP`); its legend counts the rate series' rows (`events_by_kind`), and it has no `--draft` |
| Figure 4a to c (`scripts/figures/generate_figure04.py`: `read_event_inputs`, `draw_track_row`, `align_track_panel`, `TRACK_EPOCH`, `A_LEFT_IN`, `A_B_GAP_IN`, `B_C_WIDTHS`, `B_C_WSPACE`) | Figure 3e to g (`scripts/figures/generate_figure03.py`: `read_content_inputs`, `draw_track_row`, `align_track_panel`, `TRACK_EPOCH`, `TRACK_LEFT_IN`, `E_F_GAP_IN`, `F_G_WIDTHS`, `F_G_WSPACE`) |
| `rate.comparison.FIGURE3_HELDOUT_TERMS` | `rate.comparison.FIGURE4_HELDOUT_TERMS` |
| figure ids `3e`, `3f`, `3g`, `3h` (`reported/questions.py`, `reported/behavior/common.py`) | `4a`, `4b`, `4c`, `4d` |
| figure ids `4a`, `4b`, `4c` (`reported/questions.py`, `reported/events/common.py`) | `3e`, `3f`, `3g` |

The last plan folder, `.claude/docs/plans/replay_detection_comparison/`, was removed on 2026-12-06 (in the git history before `757ab3273`). Its carried-out phases 0 to 4 are in the design docs; its three open phases (threshold robustness, validation for a performance claim, registering the Yu detector in Spyglass) are items of the "Artifacts and SWR detection" section of `TODO.md`. No plan is tracked now.

## One epoch's computation out of four more runners, 2026-12-06

Four runners kept what one epoch computes in the script. It moved into the package, name and body
unchanged; the scripts keep their names, command lines, log lines, manifests and exit codes, and drive
the loop over the epochs. The memoryless runner's `run_one` was cut in two where its detection ends and
its writes begin: its lines up to `run_epoch` are `recorded_epoch.detect_recorded_epoch`, which returns
the values the writes and the record read (`RecordedEpoch`); the writes and the epoch's record stay in
`run_one`. `memoryless_sequence/epoch.py` already held the detector's arrays-in run, so the recorded
epoch's reads have a module of their own. Paths are under `src/continuum_swr_replay/analysis/` unless
they start with `scripts/` or `tests/`. Branch `epoch-computations`.

| Old place | New place |
|---|---|
| `scripts/detection/run_memoryless_detection.py`: `NOT_ANALYZED`, `NOT_PENDING`, `find_epochs`, `_one_value` (moved) | `detection/memoryless_sequence/recorded_epoch.py` |
| `scripts/detection/run_memoryless_detection.py`: `run_one`, its lines up to `run_epoch` (split) | `detection/memoryless_sequence/recorded_epoch.py`: `detect_recorded_epoch`, returning `RecordedEpoch` |
| `tests/scripts/detection/test_run_memoryless_detection.py`: `TestFindEpochs`, `touch` | `tests/analysis/detection/memoryless_sequence/test_recorded_epoch.py` |
| `tests/scripts/detection/test_run_memoryless_detection.py`: `analyzed_keys` | `tests/support/_analyzed_epochs.py` |
| `scripts/event_evidence/detect_heldout_events.py`: `HELDOUT_PROBABILITIES`, `BIN_COLUMNS`, `EVENT_COLUMNS`, `read_raw_frame`, `run_epoch` (moved) | `event_evidence/heldout_events_epoch.py` (not `heldout_events.py`, the rule and the cohort's statistics, which the events summary reads: the epoch reads and writes files and loads `nonlocal_restriction`, and so JAX, for its column names) |
| `tests/scripts/event_evidence/test_detect_heldout_events.py`: every test but `test_main_runs_the_analyzed_epochs_and_records_its_inputs`, with their fixtures | `tests/analysis/event_evidence/test_heldout_events_epoch.py` |
| `scripts/event_evidence/score_nonlocal_restriction.py`: `SPARSE_SAMPLING_S`, `STORED_BIN_COLUMNS`, `current_epoch_inputs`, `stored_record`, `run_epoch` (moved) | `event_evidence/nonlocal_restriction_epoch.py` (a module of its own: the epoch calls `nonlocal_restriction`, and so loads JAX, and `restriction_contrasts`, which needs none, stays free of it; `nonlocal_restriction.py` is long already) |
| `tests/scripts/event_evidence/test_score_nonlocal_restriction.py`: every test but `test_the_header_names_the_fit`, `test_the_run_writes_to_the_canonical_folder` and `test_a_run_from_a_stored_fit_writes_only_into_a_folder_of_its_own`, with their fixtures | `tests/analysis/event_evidence/test_nonlocal_restriction_epoch.py` |
| `scripts/event_evidence/sum_nonlocal_restriction_windows.py`: `HOLDOUT_COLUMNS`, `run_epoch` (moved; inside their new module the names they read from it lose their `rw.` prefix) | `event_evidence/restriction_windows.py` |
| `tests/scripts/event_evidence/test_sum_nonlocal_restriction_windows.py`: every test before `_main_header`, with their fixtures | `tests/analysis/event_evidence/test_restriction_windows_epoch.py` (apart from `test_restriction_windows.py`, whose helpers `N`, `_bins`, `_holdout` and `_facts` have the same names) |

Left in the scripts, because they make the run's record or check the run before any epoch: the
memoryless runner's `run_settings`, `KNOWN_LIMITS`, `write_manifest`, `_counts`, `_failure_record`,
`_run_one_logged`, `_describe`, `run_epochs` and `_logger`; the restriction runner's `fit_settings`;
the window runner's `check_holdout_inputs` and `event_table_note`.

## One record for every figure (2026-12-06)

Every figure's `<figure>.provenance.json` is made by one function,
`visualization/figure_utilities.py:figure_record`, with one schema (`figure`,
`produced_by`, `git_commit`, `draft` and a draft's `stale`, `inputs`, `details`;
[figure-pipeline.md](../figure-pipeline.md)). The figures' own record builders were removed.
`runs.io.rel` and `runs.io.file_record` name a path under the data root but outside the
repository after `$CSR_PROCESSED_DATA_DIR/`, not as an absolute path. The spike-evidence
script's default outputs moved from `paper/figures/reality/` to
`logs/event_spike_evidence_diagnostics/` under the checkout.

| Old | New |
|---|---|
| `series_run_reader.figure_record`, `summaries_record`, `rates_record` (removed) | `figure_utilities.figure_record` with `series_run_reader.summary_paths` |
| `series_run_reader.heldout_record`, `heldout_files_record` (removed) | `figure_utilities.figure_record` with `series_run_reader.heldout_paths` |
| `draft_inputs.stored_input` (removed) | `figure_utilities.input_record` |
| `DraftReading.finish(fig, record)` | `DraftReading.finish(fig)` (the mark); the record takes `DraftReading.details()` |
| `generate_figure02.input_record` | `generate_figure02.figure_inputs` |
| `generate_supp_figure01.figure_record` | `figure_utilities.figure_record` with `generate_supp_figure01.figure_details` |
| `analyze_event_spike_evidence.DEFAULT_CACHE_DIR`, `DEFAULT_OUTPUT_DIR` (removed) | `default_cache_dir()`, `default_output_dir()` (`CACHE_DIR`, `OUTPUT_DIR` under the checkout) |

## One definition of each job, 2026-12-06

Script functions that did the job of a package function, or of each other, became one function in
the package, called by every script that did the job; a script's own computation that tests imported
moved into the package unchanged. Each script's verdict and output on the same inputs is unchanged.

| Old | New |
|---|---|
| `scripts/tables/write_regeneration_manifest.py`: `_verify_baseline` (removed) | `tables.parity.compare_table_roots(..., keys=_BASELINE_PARITY_TABLES)`; the manifest keeps its own key per table (`event_id`, not the registry's row key with the session columns) |
| `scripts/checks/table_parity.py`: `frame_problems` (removed), and the loop over the tables in `diff` | `tables.parity.table_problems(..., layout=True)` and `compare_table_roots(..., atol=0, layout=True, attrs=True, restrict=..., collect=True)` |
| `tables.parity.compare_table_roots` (a dict of drift reports; raised on the first difference) | the one comparison of two table roots: the tables, the tolerance, the keys, and the extra checks (`layout`: column order, dtypes, row order; `attrs`; `restrict` of the baseline; `collect`: report every table instead of raising) as arguments; returns a `TableParity` per table (`drift`, `problems`, `n_rows`, `attrs_moved`, `missing`) |
| `scripts/replay_models/rate/check_visit_covariate_collinearity.py`: `OUTCOME`, `OUTCOME_X_VALUE`, `OUTCOME_X_VALUE_CENTERED`, `PRODUCTS`, `LINEAR`, `CURVES`, `_EVENT_COLUMNS`, `_no_events`, `session_visits`, `add_products`, `missing_by_reason`, `gate_tables` | `analysis/replay_models/rate/visit_covariate_gate.py`, the same names and bodies; not merged with `visit_tables.Tables.visits`, which gives one session's visit covariates without the outcome columns, the counts or the check of the excluded-time keys |
| `scripts/checks/compare_regression_to_mgcv.py`: `fit_ours`, `agreement`; the names it imported from `mgcv_data_sets` for the tests (`bins_of`, `stop_bins`, `SMOOTHS`, ...) | `analysis/regression/validation/gam_comparison.py`: `fit_ours`, `agreement` (the agreement's body unchanged); the tests import the data sets' names from `mgcv_data_sets` |
| `scripts/checks/compare_interleaved_to_bam.py`: `fit_interleaved`, `agreement` | `analysis/regression/validation/bam_comparison.py`: `fit_interleaved`, `agreement` (the agreement's body unchanged) |
| the design built in both `fit_ours` and `fit_interleaved` | `regression/validation/mgcv_data_sets.smooth_design(name, frame)`: the intercept, `rew` for the Poisson sets, each smooth's constrained P-spline; returns the design, the penalty blocks and the constraints. The two agreements stay two: `gam`'s compares the centered curves and converts the strength by `tr(S_mgcv) / tr(S)`, `bam`'s the linear predictor and `log(sp / S.scale)` |
| the input block of `scripts/event_properties/measure_content_along_arms.py` and `measure_content_mass_along_arms.py` (read the event and sequence tables, check they hold the same events, group the bins by epoch, take the epochs to measure) | `analysis/event_properties/content_along_arms.sequence_bins_by_epoch(event_table, sequence_table, requested)`: returns every bin and, per epoch, its decode's SHA-256 and its bins; the mass runner keeps `event_id` and `time` of them |
| the try/except, wall clock and peak-memory block of `run_epoch` in `scripts/detection/run_artifact_detection.py`, `run_carey_detection.py` and `run_swr_detection.py` | `runs/batch.epoch_record(run, clean_up)`: `run` makes the epoch's record and writes its outputs; on an exception `clean_up` removes them and the record is the failure. `run_epoch_task` stays the logging wrapper around the epoch; `run_event_features.py`, `run_inventory_comparison.py` and `run_state_evidence.py` keep their own blocks (they add the provenance, a refusal reason, the CPU time or another memory key) |

Not merged, because they are not the same job: `run_state_evidence.py`'s `reuse_reason` and `canonical_epochs` beside `runs/epoch_records.same_run` and `epochs_to_run` (the state-evidence runner reuses an epoch only under the same code commit, clean trees and decode files by path, size and `mtime_ns`, and gives the reason; `epoch_records` compares the settings and the inputs' SHA-256 and ignores the code; `canonical_epochs` lists the analyzed epochs with a decode file, which neither function does); `measure_event_gamma.py`'s `epochs_to_measure` beside `runs/per_epoch_run.epochs_to_measure` (the first gives each epoch its SWR-inventory record and its events, the second each epoch's decode digest from the event features run); `compare_regression_to_neurospatial.py`'s `make_data` beside `mgcv_data_sets.make_data` (other data: place fields; the script runs under neurospatial's interpreter, which does not install this package).

## Figure 1's drawing moved out of its script, 2026-12-06

`scripts/figures/generate_figure01.py` keeps its docstring, the figure's height and the simulation's
settings, the placing of panel a, the layout of the figure, the save and `main`. Every function keeps its
body. Figure 1's `Example` and `plot_examples` are renamed: the memoryless comparison's
`generate_supp_figure01.py` has its own `Example` and `plot_examples` (other columns, other arguments).

| Old | New |
|---|---|
| `generate_figure01._colored_yticks`, `plot_state_diagram`, `plot_spike_scoring`, `plot_position_transitions` | `visualization/state_model_diagrams.py`, the same names (`_colored_yticks` stays private) |
| `generate_figure01.STATE_DIAGRAM_HEIGHT` | `state_model_diagrams.STATE_DIAGRAM_HEIGHT` (the script's `place_state_diagram` imports it) |
| `generate_figure01.Example`, `choose_examples`, `plot_examples` | `simulated_run_panels.StateExample`, `choose_state_examples`, `plot_state_examples` |
| `generate_figure01.plot_simulated_run`, `_next_time_at_track_start` | `simulated_run_panels.plot_simulated_run`, `_next_time_at_track_start` |
| `generate_figure01.LOCAL_EXAMPLE_LEAD_S`, `EXAMPLE_FLAG_SPREAD_S`, `THRESHOLD_LABEL_LAG_S` | `simulated_run_panels`, the same names |
| `generate_figure01.LOCAL_COLOR`, `NO_SPIKE_COLOR`, `CONTINUOUS_COLOR`, `FRAGMENTED_COLOR` | `simulated_run_panels`, the same names (the four of `STATE_COLORS`) |

## Thin drivers for Supplementary Figures S4 and S5 (2026-12-06)

The two supplement scripts keep their docstrings, their layouts, the functions that lay out
each page, their small readers of a page's tables and `main`. Their panel drawings and the
readers of panel a's inputs moved into the package, each body unchanged. Branch `thin-supp05`.

| Old place | New place |
|---|---|
| `scripts/figures/generate_supp_figure05.py`: `START_TOLERANCE_S`, `_session_key`, `ContentRows` | `visualization/covariate_stretch.py`, the same names |
| `generate_supp_figure05.py`: `read_decode` | `covariate_stretch.read_behavior_with_posterior` |
| `scripts/figures/generate_supp_figure04.py`: `read_behavior` | `covariate_stretch.read_behavior_with_dio` (not merged with the S5 reader: S4's reads the session's DIO events from the lab's database and the decode's states, S5's no DIO event and the decode's posterior) |
| `generate_supp_figure05.py` `main`: the lines that read panel a's inputs and made the record's inputs and details of them (split) | `covariate_stretch.read_content_diagram` |
| `generate_supp_figure05.py`: `PATCH_SWITCH`, `RULE_CHANGE`, `CURRENT_CELLS`, `LEAVING_CELLS`, `REWARD_CELLS`, `RECENCY_CELLS`, `VALUE_ALONE`, `VALUE_CELLS`, `VALUE_TITLES`, `VALUE_PANEL_TITLE`, `VALUE_ODDS`, `VALUE_TITLE_PT`, `RECENCY_AXIS`, `PREVIOUS_RATIO`, `RATIO_HEADROOM`, `RATIO_FLOOR`, `RATIO_AXIS`, `LENGTH_AXIS`, `LENGTH_HEADROOM`, `CLOCK_RATIO`, `STACKED_CLASSES`, `CALIBRATION`, `CALIBRATION_AXIS`, `SPLIT_LABEL_ROTATION`, `RATE_STATES`, `RATE_FLOOR`, `RATE_HEADROOM`, `UNCERTAINTY`, `UNCERTAINTY_VISITED`, `SPLIT_TERMS`, `split_terms`, `draw_stacked`, `draw_history`, `draw_slow`, `draw_calibration`, `draw_clocks`, `draw_length`, `draw_weighted_rates`, `draw_moved`, `draw_split`, `draw_previous_ratio`, `draw_curves`, `draw_recency_panel`, `draw_value` | `visualization/content_supplement_panels.py` (new: `content_series_panels.py` is about 1,500 lines), the same names |
| `generate_supp_figure04.py`: `VALUE_ONLY`, `UNCERTAINTY_MODEL`, `RULE_CHANGE`, `PATCH_STAY`, `ARRIVAL_FLOOR`, `REWARD_TITLE_RAISE_PT`, `TERM_ROTATION`, `draw_reward`, `draw_arrival`, `draw_value`, `draw_uncertainty`, `draw_rule_change`, `draw_patch_stay`, `draw_well_levels` | `visualization/rate_series_panels.py`, the same names |
| `generate_supp_figure04.py`: `draw_heldout` | `rate_series_panels.draw_variants_heldout` (the module's `draw_heldout` draws the terms of S4p) |

The S5 tests read the moved names from `content_supplement_panels`; they stay with the script,
since each draws a whole page. Left in the scripts: S4's `read_inputs`, `read_page3_inputs`,
`draw_diagram` and `generate_raster_figure` (page 2's layout, whose drawings are
`raster_panels`'), and S5's `read_summary_inputs`.

## Two runners thinner: the memoryless detector's settings and the state evidence, 2026-12-06

The memoryless runner's run settings, and the state-evidence runner's epoch and report,
moved into the package with their bodies unchanged. Each runner's command line, outputs,
manifest and printed lines are unchanged. Paths are under `src/continuum_swr_replay/analysis/`
unless they start with `src/`, `scripts/` or `tests/`. Branch `thin-runners`.

| Old place | New place |
|---|---|
| `scripts/detection/run_memoryless_detection.py`: `KNOWN_LIMITS`, `run_settings` | `detection/memoryless_sequence/run_settings.py` (not `config.py`, which holds the detector's thresholds and leaves the encoding rule out on purpose) |
| `tests/scripts/detection/test_run_memoryless_detection.py`: the six `test_settings_*` tests that call `run_settings` alone | `tests/analysis/detection/memoryless_sequence/test_run_settings.py` |
| `tests/scripts/detection/test_run_memoryless_detection.py`: `DETERMINISTIC`, `TRITON_OFF`, `DUMP`, `XLA_FLAGS_CASES`, `set_xla_flags` | `tests/support/_xla_flags.py` |
| `scripts/event_evidence/run_state_evidence.py`: `require_cpu`, `decode_file_stats`, `reuse_reason`, `canonical_epochs`, `output_paths`, `run_settings`, `run_epoch` | `event_evidence/state_evidence/epoch.py` (not `io.py`: two of them read `epoch.decode_files`, and the package imports `io`) |
| `scripts/event_evidence/run_state_evidence.py`: `CAVEATS`, `caveats`, `write_csv`, `readme` (now given the runner's name, `produced_by=`) | `event_evidence/state_evidence/report.py` (new; `summary.py` is past 1,500 lines) |
| `scripts/event_evidence/run_state_evidence.py`: `summarize` (split) | `state_evidence/report.py`: `read_epoch_windows`, `write_summary_tables`; `src/continuum_swr_replay/visualization/state_evidence_panels.py`: `draw_summary_figures`; the script's `summarize` keeps the order, the timing and the printed table |
| `tests/scripts/event_evidence/test_run_state_evidence.py`: the tests of one epoch, `reuse_reason`, `canonical_epochs` and the marks loader, with `ZONE_SIZE`, `give_exact_zero_occupancy`, `underflowing_copy` | `tests/analysis/event_evidence/state_evidence/test_run_epoch.py` |
| `tests/scripts/event_evidence/test_run_state_evidence.py`: the synthetic decode (`EPOCH` ... `run`, the fixtures `source`, `short_blocks`, `simulated`) | `tests/support/_state_evidence_decode.py` |

Left in the scripts: the memoryless runner's loop (`write_manifest`, `_counts`,
`_failure_record`, `_run_one_logged`, `_describe`, `run_epochs`, `_logger`, and `main`'s
serial and cluster paths) and its epoch's record in `run_one` (`recorded_epoch.py` says the
runner writes the tables and records the epoch). The loop does not fit `runs/batch.py`'s
`record_epochs` and `run_epochs_on_cluster` without changing what it prints, what `run.log`
holds and what a failed record holds; that is left to the lead. The state-evidence runner's
`_run_epoch_logged`, `run_epochs`, `resummarize` (the `--summary-only` mode) and `main`, and
the two CPU environment lines before any JAX import.

Not merged, because they are not the same rule: `state_evidence.epoch.require_cpu` beside
`runs.device.cpu_is_pinned` (the first raises unless `JAX_PLATFORMS` is exactly `cpu`,
`CUDA_VISIBLE_DEVICES` is empty and JAX's backend is the CPU; the second tells whether
`JAX_PLATFORMS` names no CUDA platform); `run_epoch`'s timing and memory block beside
`runs.batch.epoch_record` (it adds `cpu_s` and stamps a failed record with the code and the
decode files).

## Small pieces of script logic in the package, 2026-12-06

Computations and checks that sat in a script moved into the package unchanged (bodies identical; a
script keeps its name, command line, printed lines and exit codes); the tests of each moved with it.

| Old | New |
|---|---|
| `scripts/figures/generate_supp_figure01.py`: `detection_grid`, `check_summary_claims` | `analysis/detection/memoryless_sequence/sweep_statistics.py`: the same names |
| `scripts/checks/compare_memoryless_to_reference.py`: `window_counts`, `fields_and_thresholds` | `analysis/detection/memoryless_sequence/validation/matlab_reference.py`: the same names (the script and the reference's tests read them there) |
| `scripts/checks/simulate_interval_coverage.py`: `DAYS_PER_ANIMAL`, `SESSIONS_PER_DAY`, `STRUCTURE_SEED`, `SCHEMES`, `Setting`, `SETTINGS`, `cohort`, `_animal_day_session_weights`, `intervals`, `simulate`, `BandSetting`, `BAND_SETTINGS`, `BAND_HARD_SETTINGS`, `simulate_band` | `analysis/validation/interval_coverage.py` (new: a `validation` subpackage beside `shared_statistics.py`, which only `validation` code, the scripts under `scripts/checks/` and the tests import): the same names; the script keeps `main` |
| `scripts/event_properties/sweep_event_rule.py`: `check_rule_counts` | `analysis/event_properties/rule_sweep.py`: the same name; its tests (`tests/scripts/event_properties/test_sweep_event_rule.py`, removed) are in `tests/analysis/event_properties/test_rule_sweep.py` |
| `scripts/event_properties/measure_gamma_trigger_windows.py`: `measure`, `SIGNALS` | `analysis/event_properties/gamma_trigger_windows.py` (new; not `triggered_analysis.py`, which must stay free of `non_local_detector` and dask, `tests/repository/test_lazy_imports.py`): the same names; its tests are `tests/analysis/event_properties/test_gamma_trigger_windows.py` |
| `scripts/tables/prepare_replay_content_data.py`: `populate_behavioral_context_cache`, `build_stop_table_scope`, `_refuse_to_clobber_complete_stop_table`, `_STOP_SPLIT_COLUMNS`, the guarded import `_DataJointError`, and the check of the stops' `n_selected_events` against the event rows inside `run_prepare_data` | `analysis/event_tables/table_runner.py`: `populate_behavioral_context_cache`, `build_stop_table_scope`, `refuse_to_clobber_complete_stop_table`, `_STOP_SPLIT_COLUMNS`, `DataJointError` (the script's session loop catches it too), and `check_selected_event_sum(event_table_all, stop_table_all)` (its body the block of `run_prepare_data`, which calls it); what the build validates, writes and refuses is unchanged |
| `scripts/tables/write_regeneration_manifest.py`: `_require_one_swr_source`, `_release_files` | `analysis/event_definition/swr_source.require_one_swr_source` and `tables/io.release_files` (public names; the SWR-source check reads a release's files, which the script's file inventory also lists, so the lister went to the foundation both import); the two SWR-source tests are in `tests/analysis/event_definition/test_swr_source.py` |

## The class-structure runner thinner, 2026-12-06

`scripts/event_properties/measure_ripple_class_structure.py` keeps its two stages (`measure`,
`analyze`), the reading of the analysis's inputs, the manifest and `main`. Its simulations, spot
checks and figures moved into the package, each body unchanged; the files it writes, its figures,
its printed lines and its command line are unchanged. Branch `thin-class-structure`.

| Old | New |
|---|---|
| `measure_ripple_class_structure.SEED`, `SEPARATION_FACTORS`, `distribution_simulation`, `_matched_sample`, `step_simulation`, `_sim_row`, `spot_check_events` | `analysis/event_properties/class_or_continuum.py`, the same names |
| the label-agreement table built inside `run_analyze` (`labels.csv`) | `class_or_continuum.label_agreement(events)`; the script writes and prints it |
| `measure_ripple_class_structure.plot_distributions`, `plot_property` | `visualization/class_structure_panels.py` (new), the same names |
| `measure_ripple_class_structure.plot_spot_checks` (split: it read decode frames while drawing) | the script's `read_spot_check_windows(spots)` (the reading) and `class_structure_panels.plot_spot_checks(spots, windows, path)` (the drawing); the four cases drawn are `class_or_continuum.SPOT_CHECK_TRACE_CASES` |

Left in the script: `load_events` and `read_spot_check_windows`. Both read through
`analysis.detector_comparison` (`schema.native_event_keys`, `inventory_run.decode_path`), and
`event_properties` and `detector_comparison` may not import each other (the same rank in
`tests/repository/test_import_layering.py`'s `event_packages_import_in_order`). `measure_epoch`
and `run_measure` (the `measure` stage) are the driver.

Two names given one definition on the same branch (the strings unchanged):

| Old | New |
|---|---|
| the table names `"count_effect_curves_<count>"` spelled out in `rate/family.py`, `content/readings.py`, `rate/simulation.py`, `rate/validation/measures.py`, `visualization/rate_series_panels.py` (`RULE_CHANGE`, `PATCH_STAY`), `visualization/content_supplement_panels.py` (`PATCH_SWITCH`, `RULE_CHANGE`) and `reported/behavior/rate.py` | `analysis/replay_models/series_readings.count_effect_table(count)`, with `visit_covariates.SINCE_RULE_CHANGE` and `SINCE_PATCH_SWITCH`; the panel modules' constants keep their names |
| `reported/behavior/rate.UNCERTAINTY_MODEL` and `visualization/rate_series_panels.UNCERTAINTY_MODEL` (`"joint:unc"`) | `analysis/replay_models/rate/models.UNCERTAINTY_MODEL`; `generate_supp_figure04.py` imports it from there |

## The event figures' readers, and Figures 3 and S3's panels, out of their scripts (2026-12-06)

Figures 2 and 3 and Supplementary Figures S2 and S3 read their inputs through one module,
`visualization/events_figure_inputs.py` (the readers take the figure's draft reading, so they are
`visualization/`'s). Figure 3 and S3 keep their docstrings, layouts, the functions that make the
figures, the record and `main`; their panels moved to panel modules. Figure 2 and S2 keep their
panel drawings for now. A reader that names a panel in its refusal takes the letter from the script
(`LETTERS`, the layout's); each figure's `read_*_inputs` takes the script's `LETTERS`. Bodies are
unchanged but for that, the one held-out reading Figure 2 and S2 shared (`read_heldout_runs`), S3's
gamma levels reading their rows with `draft_inputs.analyzed_rows`, and Figure 3's track row taking
its percent formatter (`visualization/` does not import `reported/`). Branch `thin-event-figures`.

| Old | New |
|---|---|
| `generate_supp_figure02._analyzed_rows`, `_refuse_stale` | `visualization/draft_inputs.py`: `analyzed_rows`, `refuse_stale_panel` (it takes the figure and the letter) |
| `generate_supp_figure02.FIGURE`, `RECORDED_INPUTS`, `read_inputs` | `events_figure_inputs.SUPP_FIGURE02`, `SUPP_FIGURE02_INPUTS`, `read_supp_figure02_inputs` |
| `generate_supp_figure02.read_state_calibration`, `read_traces`, `read_nonlocal_probability`, `read_decoded_distance`, `read_state_fractions`, `read_rule_sweep`, `read_mua_shares`, `read_detector_agreement`, `read_mua_states` | `events_figure_inputs`, the same names |
| `generate_figure02.FIGURE`, `EXAMPLES`, `read_inputs`, `FIGURE_INPUTS`, `figure_inputs`, `example_windows` | `events_figure_inputs.FIGURE02`, `FIGURE02_EXAMPLES`, `read_figure02_inputs`, `FIGURE02_INPUTS`, `figure02_inputs`, `overlap_example_windows` |
| `generate_figure02.PARTIAL_SIDE`, `LOCAL_SWR_START_S`, `read_participation`, `check_table_against_frames`, `read_windows`, `read_session`, `detector_comparison` | `events_figure_inputs`, the same names |
| the held-out tetrode and held-out event runs' reading in Figure 2's and S2's `read_inputs` | `events_figure_inputs.read_heldout_runs` |
| `generate_figure03.read_inputs`, `TRACK_EPOCH`, `read_content_inputs` | `events_figure_inputs.read_figure03_inputs`, `TRACK_EPOCH`, `read_figure03_content_inputs` |
| `generate_supp_figure03.FIGURE_INPUTS`, `read_gamma_levels`, `read_inputs`, `EXAMPLES`, `example_windows` | `events_figure_inputs.SUPP_FIGURE03_INPUTS`, `read_gamma_levels`, `read_supp_figure03_inputs`, `SUPP_FIGURE03_EXAMPLES`, `kind_example_windows` (not merged with Figure 2's: that one checks each example's overlap subclass and the Local SWR, this one each example's kind) |
| `generate_figure03.HISTOGRAMS`, `draw_histogram`, `MEDIAN_KEY`, `MEDIAN_KEY_GAP_PT`, `median_key`, `_mean_percent`, `draw_cumulative`, `draw_state_composition`; `generate_supp_figure03.SPEED_TICKS_CM_S`, `draw_transport_speed` | `visualization/event_property_panels.py` (new), the same names |
| `generate_figure03.TRACK_COLUMN_IN`, `TRACK_WSPACE`, `F_G_WIDTHS`, `F_G_WSPACE`, `draw_track_row` | `visualization/content_along_arms_panels.py`, the same names (`draw_track_row` takes `percent_text`) |
| `generate_supp_figure03.WELL_PLACES`, `draw_well_shares`, `draw_remote_well_by_extent`, `draw_class_bars` | `content_along_arms_panels`, the same names but `draw_kind_class_bars` (Figure 2's `draw_class_bars` draws other bars: one kind, horizontal) |
| `generate_supp_figure03.SIGNALS`, `draw_gamma` | `visualization/triggered_panels.py` (new), the same names |

The tests of the moved readers are in `tests/visualization/test_events_figure_inputs.py`, and
those of the moved panels in `tests/visualization/test_event_property_panels.py`,
`test_triggered_panels.py` and `test_content_along_arms_panels.py`; the Figure 3 events they share
are in `tests/support/_figure03_tables.py`.

## Figure 2's and its supplement's drawings out of their scripts (2026-12-06)

`generate_figure02.py` and `generate_supp_figure02.py` keep their docstrings, their layouts (S2's
`COLUMNS`, `LAYOUT`, the panel grids and the settle loop; Figure 2's rows, `TRACES_CENTER`,
`fit_track_to_height` and `space_examples`), `generate_figure`, the record and save, and `main`.
Every drawing moved with its constants, the body unchanged but for two seams: the drawings that write
a percent take `percent_text` (the script passes `format_number` as before, since `visualization/`
does not import `reported/`), and `draw_triggered` takes the panel's `center` from the layout.
Branch `thin-event-figures`.

| Old | New |
|---|---|
| `generate_figure02.shift_text`, `draw_heading`, `center_heading`, `HEADING_OFFSET_PT`, `TICK_LABEL_SHIFT_PT`; `generate_supp_figure02.STACKED_YLABEL_Y` | `visualization/panel_layout.py`, the same names |
| `generate_figure02.draw_overview`, `spans`, `label_reward_well`, `OVERVIEW_START_S`, `OVERVIEW_DURATION_S`, `TRACK_LINEWIDTH`, `C_LOCAL`, `C_NOSPIKE`, `C_NL`, `C_SWR`, `C_QUIET`, `STRIP_LABEL_SHIFT_PT`, `THRESHOLD_LABEL_SHIFT_PT` | `visualization/example_event_panels.py`, the same names |
| `generate_figure02.draw_class_bars`, `draw_swr_bars`, `draw_events_bars`, `draw_detector_bars`, `draw_detector_overlap`, `draw_offsets`, `C_OTHER`, `CONTENT_CLASS_STYLES`, `DETECTOR_LABELS`; `generate_supp_figure02.draw_boundary_timing`, `TIMING_CASES`, `TIMING_NOTE`, `TIMING_BAR_COLOR`, `draw_detector_agreement`, `AGREEMENT_LABELS`, `AGREEMENT_ROWS_LABEL`, `AGREEMENT_COLUMNS_LABEL`, `AGREEMENT_COLORS`, `AGREEMENT_SAME`, `AGREEMENT_LIGHT_TEXT_FROM` | `visualization/detector_overlap_panels.py` (new), the same names |
| `generate_figure02.draw_triggered`, `C_REFERENCE`; `generate_supp_figure02.draw_no_spike_mua`, `draw_event_traces`, `NO_SPIKE_COLOR` | `visualization/triggered_panels.py`, the same names |
| `generate_figure02.draw_participation`, `REST_EVENT_X` | `visualization/participation_panels.py` (new; `heldout_gain_panels`' docstring is about the held-out gains, not participation) |
| `generate_figure02.draw_share_by_power`, `BELOW_NOTE_GAP_PT`, `SPREAD_YLABEL_Y`; `generate_supp_figure02.draw_nonlocal_mua` | `visualization/signal_share_panels.py`, the same names |
| `generate_figure02.draw_left_out_fit`, `draw_decoder_need`, `LEFT_OUT_HEADING`, `DECODER_HEADING`, `FIT_YLABEL`, `FIT_GROUPS`, `FIT_X`, `DECODER_YLABEL`, `DECODER_YLABEL_Y`; `generate_supp_figure02.draw_left_out_split`, `draw_outside_swr_series`, `draw_four_decoders`, `LEFT_OUT_YLABEL`, `SPLIT_TITLE`, `DISTANCE_LABEL`, `SERIES_START`, `PARTS_LABEL_DROP`, `FOUR_DECODER_*` | `visualization/heldout_gain_panels.py`, the same names |
| `generate_supp_figure02.draw_state_calibration`, `draw_nonlocal_probability`, `draw_decoded_distance`, `draw_state_fractions`, `draw_hpd`, `CALIBRATION_*`, `STATE_FRACTION_*`, `HPD_TICKS_CM`, `HPD_XLABEL`, `HPD_YLABEL` | `visualization/decoder_quality_panels.py` (new), the same names |
| `generate_supp_figure02.draw_rule_sweep`, `SWEEP_SCALES`, `SWEEP_TICKS`, `SWEEP_XLABELS` | `visualization/rule_sweep_panels.py` (new), the same names |

Figure 2's panel tests that called a drawing directly moved to `tests/visualization/`
(`test_detector_overlap_panels.py`, `test_participation_panels.py`, `test_signal_share_panels.py`,
`test_heldout_gain_panels.py`); their tables are in `tests/support/_figure02_tables.py`. The tests that
draw the whole figure stay with the scripts. The event tables the event tests shared through other
test files are in `tests/support/_event_property_tables.py` and `_figure03_tables.py`, and the figure
tests' `conftest.py` imports the one `paper_style` fixture (`tests/support/_paper_style.py`).

## Supplementary Figure S1's checks and drawings out of its script (2026-12-06)

`generate_supp_figure01.py` keeps its docstring, `SUMMARY_PATH`, `RECORDING_NUMBERS_PATH`, its layout
constants, `make_figure`, `figure_details` and `main`. The checks and the drawings moved with their
bodies unchanged, but for one seam: `write_recording_numbers` takes the script's `produced_by` as an
argument (`produced_by(__file__)` names the script, and a package module is not under `scripts/`), so
the file it writes is byte for byte the same. Branch `thin-s1`.

| Old | New |
|---|---|
| `generate_supp_figure01.CAPTION_SETTINGS`, `check_caption_settings`, `Example`, `EXAMPLES`, `EXAMPLE_GROUPS`, `sliding_events`, `simulated_events`, `check_recording_claims`, `write_recording_numbers` | `analysis/detection/memoryless_sequence/comparison_claims.py` (new), the same names |
| `generate_supp_figure01.SLIDING`, `STATE_SPACE`, `SIMULATED_COLOR`, `SLIDING_COLOR`, `STATE_SPACE_COLOR`, `EVENT_ROWS`, `plot_event_rows`, `plot_examples`, `plot_detection`, `plot_edge_error`, `plot_position_error`, `plot_sweep` | `visualization/memoryless_comparison_panels.py` (new), the same names |

The two tests of the settings and the examples moved to
`tests/analysis/detection/memoryless_sequence/test_comparison_claims.py`.

## Figure 6's drawings and S4's panel a out of their scripts (2026-12-06)

`generate_figure06.py` keeps its docstring, its layout (`LAYOUT`, `JOINED`, the widths, `panel_axes`,
`generate_figure`), its `read_inputs` (it names the two runs' tables and calls `series_run_reader`) and
`main`. `generate_supp_figure04.py` keeps its layouts, `read_inputs` and `read_page3_inputs` (each names
tables and calls the readers) and `main`. The bodies are unchanged. Branch `thin-f6-s4`.

| Old | New |
|---|---|
| `generate_figure06.draw_previous_event`, `draw_successive`, `draw_heldout_pair`, `PREVIOUS_EVENT`, `SUCCESSIVE`, `PREVIOUS_ODDS`, `SUCCESSIVE_LABEL`, `SUCCESSIVE_AXIS`, `FAMILY_TITLES` | `visualization/event_to_event_panels.py` (new; `content_series_panels.py` is past 1,500 lines), the same names (the script imports `PREVIOUS_EVENT` and `SUCCESSIVE` to name the tables it reads) |
| `generate_supp_figure04.draw_diagram(fig, stretch, behavior)` | `visualization/rate_covariate_diagram.draw_diagram(fig, stretch, behavior, top_in, left_in, width_in)`; the script passes its `DIAGRAM_TOP`, `DIAGRAM_LEFT`, `DIAGRAM_WIDTH` |

## Figure 7's script, second pass (2026-12-06)

`generate_figure07.py` keeps its docstring, its layout constants, `generate_figure`, `read_run`,
`read_inputs` and `Inputs`, `save`, the parser and `main`. The legend, the gallery and the examples
table moved with their bodies unchanged. `save` follows the other thin scripts: it makes the record, then
`save_checked` checks, saves the figure and writes the record, and the gallery is written after. Branch
`mpfc-figure07-thin2`.

| Old | New |
|---|---|
| `generate_figure07._stack_height`, `_example_axes`, `draw_legend`, `ROW_HEIGHTS`, `STACK_GAP`, `EXAMPLE_GAP`, `LEFT`, `RIGHT`, `TOP_IN`, `BOTTOM_IN` | `visualization/mpfc_series_panels.py` (`stack_height`, `example_axes` lose their underscore; the gallery uses them too) |
| `generate_figure07.gallery_pages`, `_example_title`, `WIDTH`, `TITLE_IN`; the drawing part of `save_gallery` | `visualization/mpfc_example_gallery.py` (new: `gallery_pages`, `example_title`, `save_gallery_pages`) |
| the table part of `generate_figure07.save_gallery` | `analysis/replay_models/mpfc/example_cells.mark_in_figure` |

## S4's second page and third-page title out of the script (2026-12-06)

`generate_supp_figure04.py` now holds only layout in `generate_raster_figure` (the figure, the grids,
the axes, the letters, the checks); the drawings are calls into `raster_panels`. `generate_figure` and
`generate_page3_figure` already only laid out and called the panels. The bodies are unchanged; the
statements keep their order, except that `panels[letter] = axes` now comes before the column's labels.
Branch `thin-s4`.

| Old | New |
|---|---|
| `generate_raster_figure`: the density image, its hidden labels and its color bar | `raster_panels.draw_density_cell(fig, ax, densities, clock, kind, k, page_height_in, bar_height_in)` |
| `generate_raster_figure`: the observed rate under an image | `raster_panels.draw_rate_cell(under, summary, kind, clock, k)` |
| `generate_raster_figure`: the y labels and the common top of the rates | `raster_panels.label_density_column(axes)` |
| `generate_raster_figure`: choosing and cutting the example session | `raster_panels.example_session_rows(visits, events)` |
| `generate_raster_figure`: a kind's session raster and title; the session's y label | `raster_panels.draw_session_cell(ax, one, one_events, kind, k)`; `raster_panels.label_session(ax, key)` |
| `generate_page3_figure`: `draw_leaving` then `set_title(..., "Before leaving, model")` | `rate_series_panels.draw_leaving_before(ax, tables)` |


## The noise rule N2, 2026-12-08

The analysis-only noise rule moved beside the visit rules, so that the reader of the
analysis-only intervals (`analysis/event_definition/analysis_exclusions.py`, which
imports only the foundation and its own package) can compare a run's recorded rule
constants with the code's (`analysis_exclusions.intervals_run_settings`, which
`analysis_only_run.run_settings` was). Paths are under `src/continuum_swr_replay/`.
Branch `rebuild-fix-a`.

| Old | New |
|---|---|
| `analysis/detection/artifacts/noise_rules.py` (removed: moved) | `analysis/event_definition/noise_rules.py` |
| `analysis/detection/artifacts/analysis_only_run.py`: `run_settings`, `TRACKING_MARGIN_S` | `analysis/event_definition/analysis_exclusions.py`: `intervals_run_settings`, `TRACKING_MARGIN_S` |


## The simplify pass on the events side, 2026-12-08

Code-quality moves with no change of output. Paths are under `src/continuum_swr_replay/`.
Branch `rebuild-simplify-e`.

| Old | New |
|---|---|
| `analysis/event_definition/noise_rules.py`: `window_blocks` (and the block finder written again in `analysis/detection/artifacts/detect.py:s_cores`) | `intervals.py`: `window_blocks` (`core_run` and `gap` now required), called by rule S and rule N2 |
| `analysis/event_definition/cohort_selection.py`: `table_visit_end_staleness(path)`, `table_exclusions_run_staleness(path)`; `analysis/replay_models/series_runner.py`: `TABLE_STALENESS` | `cohort_selection.table_staleness(path)` (both notes, in that order); `cohort_selection.stamp_table_rules(frame, visit_end, exclusions_run)` stamps both |
| `analysis/event_tables/table_runner.py`: `shards_visit_end`, `shards_exclusions_run` | `table_runner.shards_stamp(shards, read, what)`; `table_runner.shards_rules(shards)` gives both |
| `analysis/detection/artifacts/analysis_only_run.py`: `present_visits`, `setting_visits`, `read_epoch_position`, `read_lost_stretches`, `tracking_frames`, `EpochPosition`, `DIO_MARGIN_S`, `POSITION_COLUMNS` | `analysis/event_definition/visit_rule_inputs.py` (the table builders no longer import the detection package); `setting_visits(port_experiences, poke_bouts, visit_end)` takes the entry's frames, and `read_epoch_position` requires `track_graph` |
| `session_cache.py`: `cached_track_graph` (removed: no caller left); `_checked_cache_entry` | `session_cache.cached_entry` (the run of analysis-only intervals reads an epoch's entry once) |


## The frame remake out of the decoding script, 2026-12-08

The decode frame's shared names and the frame remake with its check moved, unchanged,
from `scripts/decoding/run_decoding_bandit.py` into `analysis/detection/` (the highest
package they need: they read `analysis/event_definition` and `nonlocal_events`). The
script keeps the decode driver and the command line (`remake_main`, `main`); the
commands, records, files and messages are the same. Paths are under
`src/continuum_swr_replay/`. Branch `rebuild-frame-remake`.

| Old | New |
|---|---|
| `scripts/decoding/run_decoding_bandit.py`: `organize_results`, `load_epoch_data`, `RUNNER` | `analysis/detection/decode_frame.py` |
| `scripts/decoding/run_decoding_bandit.py`: `REMAKE_RECORD_DIR`, `REMAKE_RECORD_NAME`, `REMAKE_CHANGED_COLUMNS`, `REMAKE_DROPPED_COLUMNS`, `REMAKE_ADDED_COLUMNS`, `remake_epoch_frame`, `remake_frames`, `compare_frames`, `check_epoch_frame`, `read_raw_frame_for_check`, `check_frames`, `check_recorded_epoch` and their private helpers | `analysis/detection/frame_remake.py` (`check_recorded_epoch` is now part of `check_epoch_frame`) |
| `tests/scripts/decoding/test_remake_frames.py` (all but the command line's tests, which stay) | `tests/analysis/detection/test_frame_remake.py` |


## The generic helpers of a stored piece out of the series' store, 2026-12-08

The helpers of any stored piece, which the mPFC series imports too, moved unchanged from
`analysis/replay_models/series_io.py` into the foundation module `runs/stored_pieces.py`. What
names a model, settings, a cohort, a fit or the visit rules stays in `series_io.py`. No re-export
is left: every importer names the new module. Paths are under `src/continuum_swr_replay/`.
Branch `rebuild-stored-pieces`.

| Old | New |
|---|---|
| `analysis/replay_models/series_io.py`: `NON_FINITE`, `dumps_standard_json`, `loads_standard_json`, `write_text_atomically`, `read_stored_header`, `check_part`, `part_entry`, `write_netcdf`, `read_netcdf` (and their private helpers `_encoded`, `_decoded`, `_refused`, `_COMPLEVEL`) | `runs/stored_pieces.py`, the same names |
| `analysis/replay_models/series_io._ADVICE` | `runs/stored_pieces.ADVICE` (public: `series_io` reads it too) |
| `tests/analysis/replay_models/test_series_store.py`: the tests of the standard JSON's keys and of `write_netcdf` | `tests/runs/test_stored_pieces.py` |

## The record of the analysis rules, 2026-12-10

The intervals run's settings and their check moved from `analysis_exclusions.py` into the new
module of the one record of the analysis rules,
`analysis/event_definition/analysis_rules.py` (`docs/design/2026-12-10-rules-record.md`). No
re-export is left. Branch `rebuild-rules-record`.

| Old | New |
|---|---|
| `analysis/event_definition/analysis_exclusions.py`: `intervals_run_settings`, `intervals_run_staleness`, `_leaves`, `_VISIT_RULE_CONSTANTS` | `analysis/event_definition/analysis_rules.py`, the same names |
