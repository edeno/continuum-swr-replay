# Regression pipeline code map

Every module that carries data from a decoded session to a fitted
regression, grouped by pipeline stage, with the public functions and
classes it defines (in definition order).

**Generated file — do not edit by hand.** Regenerate with
`uv run python scripts/checks/write_pipeline_map.py`;
`--check` fails when the tree and this file disagree.

Names are the anchor, not line numbers: grep the symbol. Private
symbols (`_name`) are omitted, but private *modules* are listed;
`__init__.py` re-export surfaces are omitted.

## Tables

Event, arm, patch, stop and time-bin tables built from the decoded session, plus the behavior-model table they join against.

### `src/continuum_swr_replay/analysis/behavior/covariates/_spatial_bandit_rl.py`

Beta-Bernoulli decision-variable covariates — VENDORED from Alison Comrie's `rl_helpers.py` (LorenFrankLab/SpatialBanditTask analysis code, /home/alison/Src/alison_spyglass/rl_helpers.py).

`set_nan_at_max2`, `add_ak_style_cols_to_RL_output`, `add_periswitch_cols`, `add_dvs_beta`, `add_switch_advantage_beta`, `add_stem_q_dvs_beta`, `make_full_beta_bernoulli_dv_df`

### `src/continuum_swr_replay/analysis/behavior/covariates/qvals_table.py`

Per-stop RL-model values via DataJoint — canonical, complete, timestamp-aligned.

`peri_switch_index`, `add_experienced_value_columns`, `add_beta_belief_entropy`, `canonicalize_behavior_model_columns`, `assign_stops_to_trials`, `prepare_model_values`, `build_animal`, `stop_mapping_agreement`, `require_complete_mapping`, `standardize_qvals_table`, `write_qvals_outputs`

### `src/continuum_swr_replay/analysis/decode_quality/hpc_raw_stats.py`

Raw-data quality statistics for hippocampal clusterless decoding.

`extract_discrete_transition_matrix`, `compute_hpc_raw_stats_single`, `check_transition_matrix_flags`, `apply_raw_stats_flags`

### `src/continuum_swr_replay/analysis/decode_quality/nonlocal_probability.py`

How the immobile time inside the well visits is spread over non-local probability.

`probability_counts`, `animal_probability_distribution`, `probability_share_statistics`

### `src/continuum_swr_replay/analysis/decode_quality/posterior_analysis.py`

Analysis of decoded posterior distributions.

`get_conditional_non_local_posterior`, `load_conditional_posterior`, `get_map_step_distance`, `step_distance_from_nodes`, `map_estimate_to_map_nodes`, `track_distance_cm`, `normalized_replay_position_by_swr`, `get_map_speed`, `get_posterior_stats`

### `src/continuum_swr_replay/analysis/decode_quality/quality_metrics.py`

Quality metrics for hippocampal decoding analysis.

`compute_local_decoding_error`, `local_decoding_error_statistics`, `compute_state_fraction_during_movement`, `compute_non_local_during_movement`, `compute_behavior_state_breakdown`, `compute_bout_nonlocal_dominance`, `compute_running_error_tail`, `compute_error_by_track_segment`, `compute_no_spike_firing_correspondence`, `compute_non_local_event_context`, `compute_local_state_collapse_details`, `compute_calibration_curve`, `calibration_curve_statistics`, `animal_distance_by_local_probability`, `session_state_fractions`, `state_fraction_statistics`, `session_decoder_quality`, `compute_session_quality_summary`

### `src/continuum_swr_replay/analysis/detection/artifacts/detect.py`

The artifact detector: its constants and its four rules.

`detector_constants`, `s_cores`, `t_ref_events`, `t_ca1_threshold`, `t_ca1_events`, `t_spk_events`, `t_cores`, `spike_ood`, `detect_artifacts`

### `src/continuum_swr_replay/analysis/detection/artifacts/features.py`

The artifact detector's features: S window spectra, J5 and L20 steps, spike lines.

`robust_scale`, `window_valid`, `window_centers`, `window_band_power`, `channel_specificity`, `level_jump`, `level_shift`, `robust_jump`, `reference_jump`, `persistent_step_count`, `nearest_mark_distance`, `spike_lines`

### `src/continuum_swr_replay/analysis/detection/detection_inputs.py`

What the replay detection runners read from a saved HPC decode and from each other.

`position_span_samples`, `marks_cache_dir`, `input_paths`, `marks_cache_path`, `load_marks`, `marks_sha256`, `decode_marks`, `carey_output_paths`, `memoryless_output_paths`

### `src/continuum_swr_replay/analysis/detection/nonlocal_events.py`

The paper's non-local event detector applied to a decode, on one time-indexed frame.

`theta_power_zscore`, `validate_required_session_data_keys`, `validate_results_position_time_alignment`, `align_results_to_position`, `validate_dot_event_contract`, `get_data_over_time`, `load_data_over_time`, `get_event_types`, `compute_swr_nl_event_counts`

### `src/continuum_swr_replay/analysis/detection/ripple_tetrodes.py`

Rule R-T: per epoch, keep the CA1 band tetrodes that ripple with the rest.

`TetrodeSelection`, `TetrodeSelectionError`, `check_one_channel_per_tetrode`, `select_ripple_tetrodes`

### `src/continuum_swr_replay/analysis/detection/simulated_run.py`

The simulated run of Figure 1, decoded by the switching state-space model.

`splice_remote_stationary`, `make_example_detector`, `estimate_state_space_model`, `SimulatedRun`, `DecodedSimulation`, `spike_span`, `spike_free_span`, `simulate_run`, `StateSpaceDecode`, `read_state_space_decode`, `simulate_and_decode`

### `src/continuum_swr_replay/analysis/event_definition/analyzed_time.py`

The analyzed-time read point: a decode frame held to the one analyzed-time rule.

`stamp_swr_source`, `require_swr_source`, `read_swr_table`, `publish_swr_table`, `excluded_intervals`, `swr_observed_stretches`, `swr_observed_mask`, `sampled_bounds`, `swr_event_labels`, `artifact_event_drops`, `read_artifact_event_drops`, `dropped_for_excluded_time`, `dropped_on_grid`, `with_swr_source`, `excluded_intervals_of`, `excluded_intervals_by_session`, `read_dot_with_swr_source`, `read_verified_dot`, `read_verified_dot_with_swr_source`, `analyzed_bins`, `immobile_analyzed_bins`, `rest_bins`, `swr_intervals`

### `src/continuum_swr_replay/analysis/event_definition/artifact_intervals.py`

The artifact run folder: one cores file per epoch, and the run's manifest.

`ArtifactRunError`, `EpochCores`, `cores_path`, `empty_cores`, `make_cores`, `validate_cores`, `write_cores`, `read_manifest`, `read_epoch_cores`, `epoch_artifact_intervals`

### `src/continuum_swr_replay/analysis/event_definition/artifact_masks.py`

The artifact mask: the detector's cores, padded from one table.

`core_class`, `artifact_intervals`

### `src/continuum_swr_replay/analysis/event_definition/classified_table.py`

Canonical per-non-local-event classification table.

`match_swr`, `build_classified_nonlocal_event_table`, `assert_drawn_class_matches_ripples`

### `src/continuum_swr_replay/analysis/event_definition/cohort_selection.py`

Shared whole-unit complete-case cohort selection.

`sorted_unit_ids`, `freeze_common_cohort`, `stop_cohort_suffix`, `select_stop_cohort`, `select_event_cohort`, `stop_interval_mask`, `events_in_stops`, `subset_staleness`, `select_visit_context`, `count_visit_context`, `select_events_in`, `check_visit_context_starts`

### `src/continuum_swr_replay/analysis/event_definition/decode_masks.py`

The HPC decode's masks, from the paper's SWR source.

`require_hpc_decode_sources`, `require_saved_decode_masks`, `hpc_artifact_intervals`, `hpc_ripple_power_inputs`, `HpcDecodeMasks`, `hpc_decode_masks`

### `src/continuum_swr_replay/analysis/event_definition/eligibility.py`

One analyzed-time rule for every event cohort, exposure, bin and window.

`DropReason`, `excluded_time`, `artifact_drop_reasons`, `overlaps_dropped_events`, `event_drop_reasons`, `label_drop_reasons`, `drop_labels`

### `src/continuum_swr_replay/analysis/event_definition/epoch_normalizers.py`

An epoch's run-speed baseline, shared by the decoders and the read path.

`run_speed_baseline`

### `src/continuum_swr_replay/analysis/event_definition/gallery_sample.py`

The event gallery's sample: each event's category and ambiguity, and the draw.

`event_catalog`, `stratified_sample`, `group_seed`, `select_events`

### `src/continuum_swr_replay/analysis/event_definition/immobility.py`

Canonical whole-event immobility rules for neural event cohorts.

`EventDefinitionError`, `require_time_index`, `require_canonical_speed_threshold`, `event_speeds_are_immobile`, `whole_event_immobility_mask`, `filter_event_labels_by_speed`, `validate_whole_event_immobility_contract`, `validate_nonlocal_event_probability_contract`, `filter_event_intervals_by_speed`, `intervals_from_labels`, `build_speed_eligible_event_cohort`

### `src/continuum_swr_replay/analysis/event_definition/no_spike_periods.py`

No-Spike periods: when the decoder holds the No-Spike state.

`no_spike_periods`, `level_outside_periods`

### `src/continuum_swr_replay/analysis/event_definition/nonlocal_event_rule.py`

The non-local event rule and the SWR-overlap classification of those events.

`nonlocal_probability`, `nonlocal_state_probability`, `get_confident_times`, `detect_nonlocal_events`, `positive_duration_interval_mask`, `strict_overlap_matrix`, `event_strict_overlap_keys`, `event_strict_overlap_mask`, `nonlocal_event_bins_by_swr`, `get_overlap_times`, `classify_swr_overlap`, `classify_swr_overlap_geometry`

### `src/continuum_swr_replay/analysis/event_definition/swr_source.py`

The paper's one SWR source: the direct ripple_detection 2.0 Kay inventory.

`SwrSourceError`, `swr_inventory_dir`, `artifact_intervals_dir`, `swr_source_name`, `artifact_run_of`, `swr_epoch_id`, `swr_inventory_paths`, `inventory_manifest`, `swr_epoch_id_of_session`, `event_epoch_ids`, `event_table_epochs`, `swr_source_files`, `swr_inventory_record`, `ripple_power_inputs`, `read_observed`, `artifact_intervals`, `EpochSource`, `epoch_source`, `read_swr_inventory`, `classify`, `swr_events`

### `src/continuum_swr_replay/analysis/event_definition/well_visits.py`

Which times lie inside a well visit.

`well_visit_index`, `in_well_visit`

### `src/continuum_swr_replay/analysis/event_evidence/bin_facts.py`

Per-bin facts of a decode: the spikes of each bin, whether it is inside a well visit, and whether SWR detection was observed there.

`require_swr_observed`, `decoder_bin_spike_counts`, `bin_facts`

### `src/continuum_swr_replay/analysis/event_evidence/heldout_events.py`

Non-local events chosen from held-out data: the canonical event rule applied to the fold fit's held-out state probabilities.

`labeled_frame`, `label_bins`, `event_rows`, `shared_bin_events`, `found_again_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/heldout_runs.py`

The checks of the stored held-out runs, and the held-out tetrode run's reader.

`require_trial_folds`, `require_tetrode_holdout_folds`, `read_tetrode_holdout`

### `src/continuum_swr_replay/analysis/event_evidence/likelihood_advantage.py`

Spike likelihood at decoded and actual positions, over each whole non-local event.

`advantage_from_bins`, `per_bin_advantage`, `event_scores`, `likelihood_advantage_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/nonlocal_restriction.py`

Is the non-local activity of rest the activity of sharp-wave ripples? Three decoders that differ only in when the non-local states may be occupied, scored by how well each predicts each bin's spikes.

`score_columns`, `table_models`, `table_score_columns`, `table_contrasts`, `bin_categories`, `allowed_states`, `restricted_discrete_transitions`, `continuous_block_deviation`, `filter_identity_deviation`, `smoothed_summary`, `predictive_log_scores`, `model_scores`, `check_failures`, `em_settings`, `fresh_detector`, `em_record`, `fit_fold_detector`, `fold_detector_from_record`, `stored_fold_fit`, `stored_score_differences`, `fold_log_likelihood`, `check_place_grid`, `fold_fit_scores`, `fold_check_failures`, `restriction_sums`, `share_outside_swr`, `ratio_or_nan`

### `src/continuum_swr_replay/analysis/event_evidence/participation.py`

Tetrode participation and spike rate of non-local events, against Local rest.

`local_rest_mask`, `control_starts`, `control_windows`, `windows_in_local_rest_anywhere`, `window_stops`, `tetrode_spike_counts`, `participation_and_rate`, `participation_statistics`, `participation_differences`

### `src/continuum_swr_replay/analysis/event_evidence/restriction_totals.py`

The non-local restriction contrasts over all immobile time, and outside SWRs.

`swr_margin_bands`, `place_sampling_bands`, `restriction_time_sums`, `epoch_outside_swr_gains`, `epoch_immobile_gains`, `epoch_inside_swr_gains`, `epoch_contrast_gains`, `contrast_gain_statistics`, `outside_swr_not_observed_counts`, `epoch_outside_swr_subset_gains`, `outside_swr_subset_statistics`, `outside_swr_subset_shares`, `outside_swr_gain_statistics`, `outside_swr_statistics`, `inside_swr_gain_statistics`, `immobile_gain_statistics`, `RestrictionFigureStatistics`, `restriction_figure_statistics`, `SwrAllowedStatistics`, `swr_allowed_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/restriction_windows.py`

The non-local restriction models summed over event windows.

`bin_fact_columns`, `outside_swr_bins`, `not_observed_outside_swr_bins`, `restriction_window_sums`, `window_bin_fact_sums`, `window_table`, `outside_swr_window_counts`, `window_spike_counts`, `contrast_column`, `window_contrasts`, `restriction_window_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/shared_content.py`

Shared content: during an event, do the tetrodes point to the same remote place?

`width_bins`, `width_matched`, `agreement_by_width_statistics`, `SharedContentStatistics`, `shared_content_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/spike_evidence.py`

Spike evidence of non-local events: does the prior-excluded spike likelihood favor the decoded location over the animal's?

`build_session_events`, `stored_likelihood_columns`, `stored_event_likelihood`, `window_spike_counts`, `event_metrics`, `with_event_ids`, `in_analyzed_subset`

### `src/continuum_swr_replay/analysis/event_evidence/tetrode_holdout.py`

Held-out tetrode score of each non-local event: does the rest of the population's position estimate predict a tetrode left out of the decoder better than local coding does?

`fold_blocks`, `fold_settings`, `epoch_folds`, `margin_in_bins`, `fold_training_masks`, `check_no_fold_leakage`, `animal_place_bins`, `place_sampling`, `FoldTerms`, `fold_terms`, `state_log_likelihood`, `spatial_distribution`, `predictive_log_score`, `hpd_lengths`, `rate_terms`, `spike_information`, `reference_settings`, `null_donors`, `null_pairs`, `window_rows`, `window_sums`, `heldout_terms`, `holdout_scores`, `require_run_columns`, `window_scores`, `holdout_statistics`

### `src/continuum_swr_replay/analysis/event_properties/brain_state_reference.py`

Theta, ripple and MUA levels of running and of quiet rest, the references for an event's.

`regime_masks`, `matched_window_means`, `brain_state_reference`

### `src/continuum_swr_replay/analysis/event_properties/class_or_continuum.py`

One class or two: do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power?

`sarle_bimodality`, `dip_test`, `kde_modes`, `matched_unimodal_sample`, `matched_lognormal_sample`, `two_class_mixture_sample`, `common_support`, `StepFit`, `fit_step`, `overall_step_share`, `simulate_step_data`, `sustained_level`, `kay_like_intervals`, `kay_criterion`, `simulate_ripple_events`, `event_ripple_power`, `robust_sd`, `distribution_table`, `property_frame`, `design_rows`, `step_table`

### `src/continuum_swr_replay/analysis/event_properties/content_along_arms.py`

Where along the track event content sits: each time bin's arm and place on it.

`event_place_mass`, `check_arm_orientation`, `arm_positions`, `distance_to_nearest_well`, `arm_lengths_cm`, `even_content`, `content_density_along_arms`, `leaf_and_trunk_profiles`, `log2_density_against_even`, `log2_density_ratio`, `distance_from_animal_shares`, `content_place_shares`, `epoch_place_shares`, `place_share_intervals`, `place_share_statistics`, `event_place_shares`, `event_well_counts`, `well_count_shares`, `event_patch_counts`, `patch_count_shares`, `patch_content_shares`, `event_start_end`, `start_end_shares`, `remote_well_share_by_extent`, `zone_density_statistics`

### `src/continuum_swr_replay/analysis/event_properties/content_occupancy.py`

Where non-local content sits: each content time bin's track distance to the animal and to the nearest reward well.

`well_positions`, `content_distances`

### `src/continuum_swr_replay/analysis/event_properties/content_place_rate.py`

How much the tetrodes fire, in the encoding model, at an event's decoded place.

`real_places`, `place_ranks`, `nearest_places`, `epoch_place_rates`, `low_rate_events`, `low_rate_share_statistics`, `rank_tenth_shares`

### `src/continuum_swr_replay/analysis/event_properties/event_analysis.py`

Analysis functions for manipulating and characterizing detected events.

`get_immobile_events`, `get_event_start_end_times`, `get_event_durations_ms`

### `src/continuum_swr_replay/analysis/event_properties/event_speed.py`

How fast a non-local event's content moves along the track: two measures.

`nonnegative_line`, `map_line_fit_speed`, `transport_edges`, `transport_distance`, `transport_slope_speed`, `event_speeds`, `with_event_speed`

### `src/continuum_swr_replay/analysis/event_properties/event_statistics.py`

Summary statistics of the immobile non-local events.

`compute_swr_overlap_class_counts`, `overlap_class_animal_shares`, `overlap_class_statistics`, `state_composition_statistics`, `boundary_offsets`, `boundary_offset_distribution`, `boundary_offset_statistics`, `boundary_timing_classes`, `boundary_timing_statistics`, `boundary_both_ends_differ_statistics`, `reference_medians`, `matched_reference_medians`, `event_signal_statistics`, `animal_signal_levels`, `power_change_statistics`, `rest_matched_theta_statistics`, `spike_evidence_statistics`, `peak_ripple_mode_statistics`, `animal_signal_shares`, `nonlocal_below_threshold_statistics`, `nonlocal_share_above_statistics`, `main_step_fits`, `threshold_step_statistics`, `most_steps`, `class_medians`, `animal_class_medians`, `property_distribution`, `hpd_distribution`, `hpd_tight_share_statistics`, `content_distance_distribution`, `content_distance_band_statistics`, `n_animals_in_direction`, `quadrant_fractions`, `arm_occupancy_shares`, `content_occupancy_shares`, `animal_occupancy_shares`, `n_animals_non_swr_more_at_well`

### `src/continuum_swr_replay/analysis/event_properties/gamma_power.py`

Slow- and fast-gamma power of CA1 on the decode grid: z-scored per epoch, and its change against quiet rest in dB (``power_change_db``).

`band_power`, `stretch_band_power`, `recorded_mask`, `zscore_on`, `event_means`, `samples_in_intervals`, `power_change_db`, `matched_level`, `epoch_gamma`

### `src/continuum_swr_replay/analysis/event_properties/low_rate_places.py`

The held-out tetrode evidence of events decoded at low-rate places, and the place information of the scored spikes against the events' controls.

`place_groups`, `events_outside_low_rate`, `low_rate_split_statistics`, `event_minus_control`, `LowRateStatistics`, `low_rate_statistics`

### `src/continuum_swr_replay/analysis/event_properties/nonlocal_by_signal.py`

Where the non-local time sits in ripple power and in MUA, per time bin.

`signal_bin_index`, `count_by_signal_and_probability`, `rest_signal_counts`, `nonlocal_counts`, `animal_nonlocal_shares`

### `src/continuum_swr_replay/analysis/event_properties/property_contrast.py`

Uncertainty of the SWR against non-SWR property contrasts: a nested bootstrap.

`duration_strata`, `matched_difference`, `animal_first_medians`, `bootstrap_contrasts`, `bootstrap_intervals`

### `src/continuum_swr_replay/analysis/event_properties/resolved_content.py`

The share of events with no SWR among the events whose content is resolved.

`event_widths`, `resolved_share_statistics`

### `src/continuum_swr_replay/analysis/event_properties/rule_sweep.py`

How the count of non-local events and the share with no SWR depend on the event rule's settings: a sensitivity check, not a change to the events.

`detect_classified_events`, `epoch_sweep_counts`, `rule_rows`, `sweep_statistics`, `criterion_agreement`

### `src/continuum_swr_replay/analysis/event_properties/start_and_rest_theta.py`

Each non-local event's start distance, and the theta of duration-matched quiet rest.

`start_and_rest_theta`

### `src/continuum_swr_replay/analysis/event_properties/state_by_signal.py`

Ripple power and MUA of confident Local time against confident non-local time.

`state_classes`, `state_signal_counts`, `state_distribution`, `detection_level_statistics`

### `src/continuum_swr_replay/analysis/event_properties/triggered_analysis.py`

Event-triggered analysis: signal windows around events, and their averages.

`get_signal_windows`, `compute_triggered_average_curves`, `triggered_windows`, `animal_window_medians`, `triggering_events_in`, `epoch_labels`, `animal_quartiles`, `animal_balanced_quartiles`, `lag_column`, `frame_event_counts`, `event_start_windows`, `epoch_trigger_windows`, `stored_windows_of`, `stored_triggered_curves`, `stored_animal_window_medians`, `stored_no_spike_trace`

### `src/continuum_swr_replay/analysis/event_tables/_common.py`

Shared parts of the per-grain table builders.

`align_posterior_to_dot`, `safe_mode`, `first_row_floats`, `strict_mean`, `strict_sum`, `align_count_matrix`, `assert_event_label_alignment`, `assert_single_session_alignment`

### `src/continuum_swr_replay/analysis/event_tables/arm_patch_tables.py`

Canonical arm- and patch-grain builders: one row per (event, arm) / (event, patch).

`build_event_arm_table`, `build_event_patch_table`

### `src/continuum_swr_replay/analysis/event_tables/bouts.py`

Immobility bouts: where a stop begins and ends, and what falls inside one.

`nearest_well_distance_cm`, `immobility_bout_intervals`, `bout_exposure_s`, `summarize_bout_location`, `bout_start_context`, `time_since_stop`, `assign_bout`

### `src/continuum_swr_replay/analysis/event_tables/event_table.py`

Canonical event-grain builders: one row per non-local event.

`build_event_table`, `build_event_sequence_table`

### `src/continuum_swr_replay/analysis/event_tables/prepare_data.py`

The per-session replay-table build and the corpus-level steps around it.

`session_cache_dir`, `behavioral_context_cache_path`, `load_behavioral_context`, `cached_port_experiences`, `well_visit_times`, `session_cache_record`, `session_cache_staleness`, `time_mask_staleness`, `build_session_tables`, `assemble_canonical_tables`, `standardize_event_arm`

### `src/continuum_swr_replay/analysis/event_tables/retrospective_metrics.py`

Per-event retrospective metrics: does an event's replay content align with the arm the animal visited next (or just left)?

`arm_path_well_to_well`, `chosen_arm_fraction`, `chosen_arm_fraction_prev`, `ends_at_next`, `ends_at_prev`, `contains_path_to_next`, `contains_path_from_prev`, `chosen_patch_fraction`, `ends_at_next_patch`, `compute_retrospective_metrics`

### `src/continuum_swr_replay/analysis/event_tables/stop_table.py`

Canonical stop-grain builder: one row per stopping period.

`build_stop_table`, `add_nonlocal_swr_split`

### `src/continuum_swr_replay/analysis/event_tables/table_contracts.py`

Scientific table contracts beyond the generic covariate schema stamp.

`require_visit_context_labels`, `event_bin_total_column`, `validate_event_arm_table`, `validate_event_patch_table`, `validate_requested_standardization`, `validate_canonical_table_contract`, `validate_and_match_fit_results`

### `src/continuum_swr_replay/analysis/event_tables/timebin_tables.py`

Within-stop event-onset table.

`build_event_onset_table`

### `src/continuum_swr_replay/tables/event_ids.py`

Stable row identities: the ``event_id`` and ``stop_id`` hashes.

`hash_event_id`, `validate_event_ids`, `hash_stop_id`

### `src/continuum_swr_replay/tables/session_keys.py`

The natural key for one recording session: (animal, session_date, epoch).

`unit_key`, `fit_by_columns`, `unit_fields`, `session_key_set`, `n_sessions`, `session_key_frame`, `subset_max_per_animal`, `one_session`, `present_session_columns`, `require_session_unique_ids`

## Covariates

Predictor construction: the timing clocks, the history blocks, the candidate-arm block, standardization, and the name registry.

### `src/continuum_swr_replay/analysis/behavior/covariates/candidate_arm.py`

Shared derivation of candidate-arm predictors.

`broadcast_candidate_arms`, `attach_candidate_arm_covariates`, `eq_indicator`, `eq_indicator_or_nan`

### `src/continuum_swr_replay/analysis/behavior/covariates/clocks.py`

Canonical arrival and outcome-availability clocks for behavioral history.

`trial_arrival_times`, `trial_outcome_times`

### `src/continuum_swr_replay/analysis/behavior/covariates/context.py`

Time-local behavioral location and completed-trial context.

`behavioral_location_from_port_experiences`, `summarize_behavioral_location`, `add_trial_context`, `trial_context_at_times`

### `src/continuum_swr_replay/analysis/behavior/covariates/definitions.py`

Machine-readable scientific definitions for model-facing covariates.

`Availability`, `QueryClock`, `CovariateDefinition`, `definition_for`, `definitions_frame`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/_common.py`

Shared port-experience validation for the history covariates.

`prepare_port_experiences`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/diagnostics.py`

Diagnostic per-animal fitted-alpha leaky-Q learner.

`q_all_arm`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/reward_history.py`

Reward-history covariates: rolling reward counts and recent reward rates over an arm's last visits, plus stop-level reward histories.

`rolling_reward_count_all_events`, `log1p_known_visit_count_all_events`, `recent_reward_rate_all_events`, `recent_trial_reward_rate`, `lagged_trial_rewards`, `reward_history_basis_features`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/value_block.py`

Canonical qvals value-block and arm-uncertainty joins.

`load_contingency`, `attach_contingency_value_block`, `attach_arm_uncertainty`, `assert_qvals_aligned`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/value_uncertainty.py`

Value and uncertainty covariates computed from the behavioral stream: the canonical leaky-Q value history and the model-free behavioral-uncertainty covariates.

`canonical_port_value_history`, `canonical_trial_switch_history`, `validate_uncertainty_inputs`, `add_uncertainty_covariates`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/visit_recency.py`

Visit-recency covariates: how recently (and whether ever) each arm was visited, at event time.

`center_visit_recency_within_event`, `spline_visit_recency_within_event`, `visit_recency_all_events`, `arm_never_visited_all_events`, `visit_recency_and_never_visited_all_events`

### `src/continuum_swr_replay/analysis/behavior/covariates/interactions.py`

The interaction (product) design columns, each declared once with its factors.

`factor_source`, `interaction_product`, `attach_interactions`

### `src/continuum_swr_replay/analysis/behavior/covariates/spatial.py`

Graph-spatial helpers for per-arm predictors and QC metrics.

`dist_to_arm_from_well`, `arm_dist_rank`, `arm_adjacency`, `path_continuity`

### `src/continuum_swr_replay/analysis/behavior/spatial_mapping.py`

Map decoded replay positions to spatial units (arms, patches).

`map_estimate_to_patch`, `map_estimate_to_arm`, `arm_to_well`, `well_to_arm_set`, `single_arm_from_well`, `arms_of_wells`, `arm_to_patch`, `build_well_to_arm_map`, `stay_indicator_from_patches`, `stay_indicator`

### `src/continuum_swr_replay/analysis/event_tables/content_response.py`

Which per-event response the content ladders are fit on.

`resolve_response_column`, `default_response_for_estimator`, `resolve_response_choice`, `validate_fraction_response`, `renormalize_fraction_over_candidates`

### `src/continuum_swr_replay/analysis/event_tables/uncertainty.py`

Per-event decoder-confidence summaries from the arm-marginal posterior.

`posterior_peak_mean`, `posterior_entropy_mean`, `posterior_hpd_width`, `posterior_hpd_widths`

### `src/continuum_swr_replay/analysis/replay_models/content/uncertainty_content.py`

Model-light estimands for reward-belief uncertainty and replay content.

`assign_within_arm_quantiles`, `build_trial_leaf_table`, `hierarchical_quartile_profile`, `paired_quartile_contrasts`, `summarize_mu_coefficients`, `within_arm_horserace`, `summarize_horserace`, `restrict_to_analysis_cohort`, `analysis_cohort_counts`, `select_example_session`, `quartile_profiles_and_contrasts`

### `src/continuum_swr_replay/analysis/replay_models/covariate_timing.py`

Per-covariate pre/post-outcome timing registry + model-build enforcement.

`timing_of`, `assert_predictor_timing`

### `src/continuum_swr_replay/tables/covariate_registry.py`

Covariate naming contract -- the runtime half of the 2026-08-21 rename.

`row_keys`, `Entry`, `canonical_names`, `RegistryError`, `validate`, `assert_canonical_vocabulary`, `assert_unique_scientific_rows`, `stamp_covariate_schema`, `require_covariate_schema`

### `src/continuum_swr_replay/tables/standardization.py`

Pooled-global standardization of continuous covariates (`<col>_z`).

`attach_standardized`, `assert_standardized_present`, `assert_standardized_matches_reference`, `z_reference_path`, `save_reference`, `load_reference`

## Specs

The single source of truth for every model ladder, and the design constants the ladders share with the covariate builders.

### `src/continuum_swr_replay/analysis/behavior/design_constants.py`

Design constants shared by the covariate builders and the model ladders.

_No module-level public symbols._

### `src/continuum_swr_replay/analysis/replay_models/model_specs.py`

Model definitions for replay content analysis.

`ModelSpec`, `default_content_model_names`, `leaf_only_predictors`, `rung_predictors`, `restrict_to_leaf_arms`, `leaf_only_cohort`, `ComparisonRung`, `resolve_comparison_rungs`, `add_arm_fixed_effects`

## Fitters

Estimators and the per-session fit machinery each runner calls.

### `src/continuum_swr_replay/analysis/behavior/history_basis.py`

The raised-cosine history basis and the projection of a lag matrix onto it.

`raised_cosine_history_basis`, `reward_basis_from_lags`

### `src/continuum_swr_replay/analysis/regression/bands.py`

Simultaneous bands for a curve on a fixed grid.

`Band`, `simultaneous_band`, `across_session_band`

### `src/continuum_swr_replay/analysis/regression/calibration.py`

The declared log penalty of a smooth term: the one that gives a target edf.

`EdfCalibration`, `log_penalty_for_edf`

### `src/continuum_swr_replay/analysis/regression/collinearity.py`

How well the other terms of a fit explain each term, on what the likelihood sees.

`weighted_design`, `concurvity`, `vif`, `term_collinearity`, `not_measured`, `separable`

### `src/continuum_swr_replay/analysis/regression/constants.py`

The shared fitter's numerical rules, in one place.

`check_log_penalty`

### `src/continuum_swr_replay/analysis/regression/contrasts.py`

Linear functionals of a fit: a scalar ``c' beta`` and its exact variance.

`Contrast`, `range_grid`, `range_mean_contrast`, `coefficient_contrast`, `used_coefficients`, `evaluate_contrast`

### `src/continuum_swr_replay/analysis/regression/folds.py`

Folds of whole trials, balanced by destination well, long stays cut into pieces.

`trial_segments`, `trial_bin_share`, `task_segment_starts`, `capped_groups`, `trial_folds`, `trial_folds_and_groups`

### `src/continuum_swr_replay/analysis/regression/influence.py`

How much each group of a fit's rows moves the fit: leave-one-group-out influence and leverage from one Newton step at the stored fit, with no refit.

`GroupInfluence`, `group_influence`, `fit_penalty`, `term_shifts`

### `src/continuum_swr_replay/analysis/regression/interleaved.py`

The interleaved search of mgcv's ``bam`` (``bgam.fitd`` with ``Sl.fitChol``), pooled over many responses on one design.

`InterleavedControl`, `InterleavedSearch`, `interleaved_search`

### `src/continuum_swr_replay/analysis/regression/likelihoods.py`

Log-likelihoods of the shared fitter and their derivatives on the eta scale.

`Likelihood`, `Poisson`, `Bernoulli`, `Gaussian`, `softmax_by_group`, `GroupedSoftmax`, `mean`, `draw`

### `src/continuum_swr_replay/analysis/regression/newton.py`

Penalized Newton fit at fixed penalty strengths, in float64.

`NewtonFit`, `running_away_columns`, `penalized_newton`

### `src/continuum_swr_replay/analysis/regression/padding.py`

Rows padded to a few bucket sizes, so that a jitted kernel compiles once per bucket rather than once per session.

`bucket_size`, `group_starts`, `group_sizes`, `pad_values`, `Rows`, `Groups`, `pad_rows`, `pad_groups`

### `src/continuum_swr_replay/analysis/regression/per_response.py`

Each response's own log penalties, chosen by its own REML, on one shared design (:func:`.responses.select_response_penalties` with ``choice="per_response"``).

`PerResponseInterleaved`, `PerResponseFit`, `select_per_response`, `fit_each_response`

### `src/continuum_swr_replay/analysis/regression/pspline.py`

Cubic P-splines: a B-spline basis on fixed, equally spaced knots.

`ConstrainedSmooth`, `PSplineBasis`, `difference_penalty`, `sum_to_zero_constraint`, `point_constraint`, `penalty_rank`

### `src/continuum_swr_replay/analysis/regression/record.py`

The fit-row record: one row per (model, kind, unit of the fit) of every fit.

`NoFit`, `PenaltySet`, `PenaltyEntry`, `reml_outcomes`, `FitRecord`

### `src/continuum_swr_replay/analysis/regression/reml.py`

Penalty strengths by restricted maximum likelihood (REML), with exact derivatives.

`PenaltySearchNotConverged`, `FreeDirection`, `PenaltyBlock`, `SessionData`, `RemlScore`, `PooledScore`, `in_null_space`, `SetAsideSession`, `PenaltySearch`, `PooledFit`, `assemble_penalty`, `free_basis`, `reml_and_derivatives`, `pooled_reml`, `RefitEnd`, `SessionRefit`, `refit_session`, `refine_penalties`, `select_penalties`, `fit_at_penalties`

### `src/continuum_swr_replay/analysis/regression/responses.py`

Many responses on one shared design, each with its own coefficients, and a pooled REML choice of the penalties over them, in float64.

`KeptChunks`, `device_limit`, `ResponseFits`, `PooledResponseFit`, `Inactive`, `fit_responses`, `grid_responses`, `select_response_penalties`

### `src/continuum_swr_replay/analysis/regression/runtime.py`

How the fitter's JAX code runs: float64 for each call, one device, float64 kernels, and a log of the programs traced.

`in_float64`, `live_programs`, `CompileLog`, `float64_kernel`

### `src/continuum_swr_replay/analysis/regression/sessions.py`

The fitting loop: one design, one fit for each unit of the fit.

`UnitNotFitted`, `NumericalFitFailure`, `DesignNotIdentified`, `UnitDesign`, `UnitFit`, `held_from`, `fit_units`, `fit_sessions`

### `src/continuum_swr_replay/analysis/regression/simulation.py`

The simulation engine: a planted truth drawn on a model's own rows, fitted by the real code.

`Model`, `InsideScenario`, `OutsideScenario`, `Simulation`, `SimulationResult`, `data_seed`, `bootstrap_seeds`, `planted_value`, `PreparedDraws`, `prepare_draws`, `draw_data_set`, `fit_model`, `run_columns`, `run`, `summarize`

### `src/continuum_swr_replay/analysis/regression/support.py`

The support rule: whether a session's design can estimate a simple term.

`Removed`, `Support`, `level_support`, `binary_support`, `slope_support`, `zero_split_support`, `design_support`, `require_tested_penalized`

### `src/continuum_swr_replay/analysis/regression/terms.py`

Model terms and the design they build, the same for every session.

`copy_name`, `log_penalty_from_prior_sd`, `Category`, `Smooth`, `LinearFunctional`, `SmoothSum`, `Slope`, `Offset`, `Standardization`, `standardization`, `DesignTerm`, `term_reads`, `DesignCache`, `term_name`, `design_names`, `with_penalty`, `smooth_basis`, `SessionDesign`, `LinearPredictor`, `Design`, `UnitFitRefused`, `ColumnsTooSmall`, `build_design`

### `src/continuum_swr_replay/analysis/regression/units.py`

The reduction of one estimate per unit of a fit, and the values of a fit's records.

`unit_values`, `unit_estimate`, `unit_summary`, `unit_series`, `without_value_column`, `summarize_units`

### `src/continuum_swr_replay/analysis/replay_models/_fit_diagnostics.py`

Shared fit-diagnostics helpers: convergence, separation, warning capture, flag counts.

`fit_status`, `separated_terms`, `capture_fit_warnings`, `count_fit_quality_warnings`, `flagged_separated`, `fit_flag_counts`, `flagged_nonconverged`, `fold_flag_counts`

### `src/continuum_swr_replay/analysis/replay_models/choice/choice_prediction.py`

Does replay content predict the next choice?

`predict_arm_fractions`, `build_residualized_choice_dataset`, `build_choice_dataset`, `fit_choice_model`, `choice_swr_split_models_for_source`, `fit_choice_blocks`

### `src/continuum_swr_replay/analysis/replay_models/choice/shuffles.py`

Null-distribution generators for replay content QC.

`circular_time_shuffle`, `stop_label_shuffle`, `next_arm_circular_shift`

### `src/continuum_swr_replay/analysis/replay_models/content/dirichlet_multinomial.py`

Dirichlet-multinomial fitter for replay content over candidate categories.

`event_loglik`, `multinomial_log_constant`, `fit_dirichlet_multinomial`, `cross_validate_dirichlet_multinomial`, `concentration_cols_for_cohort`, `animal_pooled_log_phi`, `resolve_pooled_log_phi`, `fit_sessions_dirichlet_multinomial`

### `src/continuum_swr_replay/analysis/replay_models/content/simulation.py`

Synthetic-data generators for validating the conditional Poisson model.

`sample_arm_design`, `simulate_counts`, `simulate_with_event_covariates`, `simulate_dirichlet_multinomial_counts`, `simulate_autocorrelated_counts`, `SyntheticEnv`, `make_synthetic_env`, `simulate_posterior_bumps`, `simulate_hard_vs_soft_counts`, `make_bandit_track_graph`, `simulate_full_pipeline`

### `src/continuum_swr_replay/analysis/replay_models/fitting.py`

Per-session model fitting for the replay content model hierarchy.

`poisson_estimator_name`, `event_clustered_covariance`, `within_group_full_rank`, `fit_conditional_poisson`, `parse_unidentified_terms`, `conditional_linear_predictor`, `fit_null_model_conditional`, `fit_null_model_conditional_logit`, `fit_conditional_logit`, `conditional_logit_or_reason`

## Runners

Command-line entry points that fit or plot a ladder.

### `scripts/behavior/build_qvals_table.py`

Per-stop RL-model values via DataJoint — canonical, complete, timestamp-aligned.

`run_build_qvals_table`, `main`

### `scripts/decoding/_decode_runner.py`

The flow both decode runners share, and the record of what differs.

`save_results_and_model`, `organize_results`, `run_decode`, `parse_decode_args`

### `scripts/decoding/measure_decoder_quality.py`

Measure each analyzed epoch's decoder quality: Local-state error, state fractions, calibration.

`measure_epoch`, `main`

### `scripts/decoding/measure_nonlocal_probability.py`

Count each epoch's immobile time bins inside the well visits by non-local probability.

`measure`, `main`

### `scripts/decoding/run_decoding_bandit.py`

Main script for running continuum neural decoding on spatial bandit task data.

`generate_figurl`, `run_decode`, `main`

### `scripts/decoding/run_decoding_contfrag.py`

Run Continuous-Fragmented (ContFrag) decoding on spatial bandit task data.

`contfrag_detector_kwargs`, `run_decode`, `main`

### `scripts/decoding/store_example_session.py`

Store the recording of one epoch that a figure draws beside its decode.

`session_tables`, `main`

### `scripts/detection/run_artifact_detection.py`

Detect LFP and spike artifacts in every epoch's CA1 data, on CPU.

`detector_constants`, `run_settings`, `reference_lfp`, `run_epoch`, `summary`, `register_epochs`, `build_parser`, `main`, `run`

### `scripts/detection/run_carey_detection.py`

Run Carey's candidate detector on every epoch's CA1 LFP and multiunit spikes.

`swr_run_inputs`, `observation_table`, `run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/tables/_table_runner.py`

The runner parts the table drivers share.

`find_sessions`, `find_contfrag_sessions`, `read_disjoint_shards`, `publish_replay_tables`, `publish_contfrag_tables`

### `scripts/tables/assemble_contfrag_shards.py`

Assemble disjoint per-animal ContFrag shards into one canonical bundle.

`assemble_contfrag_shards`, `main`

### `scripts/tables/assemble_replay_content_shards.py`

Assemble disjoint Replay table shards into one canonical candidate bundle.

`assemble_replay_content_shards`, `assemble_replay_stop_shards`, `main`

### `scripts/tables/build_timebin_tables.py`

Build the within-stop event-onset table over all sessions.

`build_one`, `validate`, `main`

### `scripts/tables/prepare_contfrag_replay_content_data.py`

Build canonical replay-content tables from ContFrag decoding results.

`build_contfrag_tables`, `build_parser`, `configure_paths`, `main`

### `scripts/tables/prepare_replay_content_data.py`

Build the four canonical replay-content tables across all sessions.

`populate_behavioral_context_cache`, `build_stop_table_scope`, `run_prepare_data`, `main`

### `scripts/tables/refresh_contfrag_behavioral_covariates.py`

Rebuild ContFrag tables while reusing immutable posterior aggregates.

`refresh_contfrag_behavioral_covariates`, `main`

### `scripts/tables/write_regeneration_manifest.py`

Validate candidate covariate bundles and write a release manifest.

`write_manifest`, `main`

## Aggregation

Across-session and across-animal summaries, contrasts and model comparison over the per-session fits.

### `src/continuum_swr_replay/analysis/event_tables/summaries.py`

Per-event replay summaries from decoder outputs.

`posterior_to_arm_marginal`, `arm_map_from_posterior`, `n_nonlocal_bins`, `nonlocal_weight_sum`, `posterior_mass_total`, `arm_count_hard`, `arm_count_soft`, `arm_posterior_mass`, `arm_fraction_from_event_total`

### `src/continuum_swr_replay/analysis/event_tables/trajectory.py`

Per-event replay-trajectory rollups, shared by both event-table builders.

`brain_state_means`, `ahead_behind_summary`, `uncertainty_extra`, `trajectory_dynamics`, `compute_trajectory_rollups`

### `src/continuum_swr_replay/analysis/replay_models/choice/retrospective.py`

Retrospective alignment of replay content with the next choice.

`at_well_event_cohort`, `freeze_retrospective_cohort`, `retrospective_alignment_with_shuffle`, `family_unit_counts`, `retrospective_status`, `select_event_subset`, `retrospective_alignment_by_session`

### `src/continuum_swr_replay/analysis/replay_models/choice/stay_leave.py`

Replay content × reward outcome → behavioral change.

`StopSummaryConfig`, `stop_replay_summary`, `fit_is_stay_logistic_per_session`, `fit_is_stay_pooled_gee`, `role_content_column`, `fit_stay_leave_roles`, `cross_session_role_summary`, `pooled_gee_role_summary`, `smallest_adjusted_p`, `stop_cohort_counts`, `fit_status_counts`

### `src/continuum_swr_replay/analysis/replay_models/choice/switch_analysis.py`

Switch-aligned timing analysis for patch-switch prediction.

`build_switch_aligned_table`, `build_control_aligned_table`, `stop_patch_replay`

### `src/continuum_swr_replay/analysis/replay_models/cohort_audit.py`

Per-model cohort / drop-profile audit records.

`is_qvals_sourced_column`, `is_qvals_gap_column`, `attach_has_qvals_row`, `qvals_gap_event_ids`, `cohort_record`, `fitted_cohort_record`, `classify_drops`, `event_drop_buckets`, `drop_profile`, `escape_note_field`, `estimator_skip_note`, `records_from_common_cohort_provenance`, `write_cohort_audit`, `term_diagnostics`

### `src/continuum_swr_replay/analysis/replay_models/content/model_checking.py`

Model checking utilities for the replay content model hierarchy.

`cross_validate_conditional_poisson`, `compute_pearson_residuals`

### `src/continuum_swr_replay/analysis/replay_models/content/model_comparison.py`

Compare nested models via AIC, BIC, and likelihood ratio tests.

`fit_metric_statistics`, `compare_nested_models`, `summarize_comparison`, `run_full_hierarchy_comparison`

### `src/continuum_swr_replay/analysis/replay_models/contrast_aggregation.py`

Shared audited aggregation for the is_swr contrast ladders (rate + content).

`std_factor`, `sd_covariate`, `separated_for_term`, `unidentified_for_term`, `TermSessionGate`, `gate_term_sessions`, `session_se`, `typical_session_se`, `pct_significant_sessions`, `gated_term_statistics`, `aggregate_contrast`, `specs_from_ladder`, `concentration_specs`, `audited_content_contrast`, `renormalized_rungs`, `contrast_fit_inputs`, `select_outcome_stratum`, `sd_reference`, `prepare_cohorts`, `assemble_arm`, `assemble_patch`, `prepare_session`

## Readers and QA

Artifact I/O, provenance gating, and the diagnostics that check the tables and the fits.

### `scripts/checks/_memoryless_reference.py`

The Widloski & Foster detector as its MATLAB computes it, for a sorted 1-D track.

`ReferenceThresholds`, `decode_windows`, `center_and_spread`, `forward_jumps`, `runs_of_kept`, `merge_runs`, `dispersion_bins`, `ReferenceDetection`, `detect`, `set_aside_pairs`, `shuffle_statistics`, `shuffle_p_values`

### `scripts/checks/_mgcv_data_sets.py`

The synthetic data sets of the mgcv comparisons, shared by ``compare_regression_to_mgcv.py``, ``compare_interleaved_to_bam.py`` and the tests: each is built from a fixed seed (:func:`make_data`).

`stop_bins`, `bins_of`, `make_data`

### `scripts/checks/_regression_reference.py`

Reference cases of the shared regression fitter, and the rule that compares them.

`plain`, `differences`, `run`

### `scripts/checks/_report.py`

Report helpers shared by the QA and PFC audit scripts: the run's command line, markdown tables.

_No module-level public symbols._

### `scripts/checks/american_spelling.py`

Find, or fix, British spellings in the repository's tracked text.

`americanize`, `americanize_prose`, `americanize_notebook`, `read_as`, `americanized`, `tracked_files`, `british_spellings`, `fix`, `main`

### `scripts/checks/audit_event_patch_fraction.py`

Audit a candidate event-patch table against its pre-change reference.

`assert_row_and_column_order`, `real_arm_bins`, `assert_fraction_definition`, `assert_matches_arm_fractions`, `main`

### `scripts/checks/audit_stop_table_reward_history.py`

Audit a candidate stop table against its pre-change reference.

`assert_row_and_column_order`, `incomplete_share`, `assert_prefix_per_session`, `main`

### `scripts/checks/check_data_availability.py`

Check data availability for all sessions in the spatial bandit task.

`check_position`, `check_spikes`, `check_ripple`, `check_theta`, `check_dios`, `check_session`, `main`

### `scripts/checks/check_fit_provenance.py`

Report whether every fitted artifact is still current for the tables it read.

`artifact_for_sidecar`, `find_sidecars`, `resolve_input`, `check_artifact`, `propagate_stale`, `format_line`, `main`

### `scripts/checks/check_stored_folds_reproduce.py`

Check that the held-out runs' stored folds are the fold rule's folds.

`epoch_folds_check`, `main`

### `scripts/checks/compare_interleaved_to_bam.py`

Compare the interleaved search of the responses fitter with mgcv's ``bam``.

`fixture_path`, `fit_interleaved`, `agreement`, `run_bam`, `main`

### `scripts/checks/compare_memoryless_to_reference.py`

Run the port and the reference's own arithmetic on one input, and compare.

`window_counts`, `overlap`, `shuffle_permutations`, `p_values`, `passes`, `compare`, `reference_row`, `fields_and_thresholds`, `compare_variants`, `decode_sweep_cell`, `sweep_totals`, `main`

### `scripts/checks/compare_mpfc_series_to_mgcv.py`

Compare the mPFC series' fits with mgcv on one synthetic recording day.

`pieces`, `make_day`, `block_names`, `readings`, `linear_predictor`, `deviance`, `worse`, `scores_at`, `one_cell`, `fixed_log_penalties`, `fit_ours`, `export`, `null_checks`, `setup`, `line_points`, `jobs_of`, `job_id`, `run_mgcv`, `mgcv_log_penalties`, `fixed_agreement`, `reml_agreement`, `curvature`, `pooled_lines`, `stacked_agreement`, `fixture`, `main`

### `scripts/checks/compare_regression_reference.py`

Fit a real slice with the shared regression fitter, and compare it with a stored fit of the same slice.

`rate_sessions`, `content_sessions`, `rate_records`, `content_records`, `real_slice`, `why_not_a_write_folder`, `main`

### `scripts/checks/compare_regression_to_current_fitters.py`

Compare the shared fitter without a penalty with the content fitter on real sessions.

`content_coefficients`, `largest_relative_difference`, `main`

### `scripts/checks/compare_regression_to_mgcv.py`

Compare the shared regression fitter with mgcv on small synthetic data sets.

`fit_ours`, `agreement`, `run_mgcv`, `main`

### `scripts/checks/compare_regression_to_neurospatial.py`

Fit a one-term Poisson model with neurospatial's REML and write the fixture.

`make_data`, `main`

### `scripts/checks/compare_to_golden_baseline.py`

Diff a candidate replay_content root against a frozen golden baseline.

`main`

### `scripts/checks/compute_hpc_raw_stats.py`

Compute raw-data QC stats for hippocampal clusterless decoding.

`main`

### `scripts/checks/diagnose_trial_detection.py`

Diagnostic figures for trial-detection and predictor semantics.

`figure_trial_sanity`, `figure_predictor_collapse`, `main`

### `scripts/checks/freeze_regression_baseline.py`

Freeze the current canonical tables and model outputs as a read-only baseline.

`freeze`, `main`

### `scripts/checks/mutation_check.py`

Objective AST mutation check for value-critical builder logic.

`check`, `main`

### `scripts/checks/run_quality_metrics.py`

Compute decoding quality metrics across all sessions.

`maybe_merge_raw_stats`, `load_all_sessions`, `print_summary`, `plot_diagnostics`, `main`

### `scripts/checks/run_simulations.py`

Run a model's scenario list through the simulation engine.

`output_dir`, `run`, `warnings`, `main`

### `scripts/checks/simulate_declared_penalty.py`

The declared-penalty rule for a per-session smooth, in simulation.

`Config`, `visit_bins`, `durations`, `cells`, `cohort`, `expected_counts`, `planted_contrast`, `scenarios`, `design_at`, `contrast_vector`, `model_at`, `calibrate`, `model_name`, `simulation`, `table`

### `scripts/checks/simulate_interval_coverage.py`

Coverage of the animal-balanced interval under three ways to resample.

`Setting`, `cohort`, `intervals`, `simulate`, `BandSetting`, `simulate_band`, `main`

### `scripts/checks/summarize_cohort_audits.py`

Concatenate and flag every ``*_cohort_audit.csv`` under the outputs dir.

`load_all`, `flag`, `main`

### `scripts/checks/summarize_stage6_fdr.py`

Print Stage 6's per-role cross-session FDR table for a saved bundle.

`main`

### `scripts/checks/table_parity.py`

Regenerate the canonical tables into a scratch root and diff two roots.

`regen`, `frame_problems`, `diff`, `main`

### `scripts/checks/time_regression_fitter.py`

Time the shared regression fitter on fixed synthetic workloads: wall time and peak memory, the first call apart from the calls after it.

`visit_bins`, `rate_inputs`, `content_inputs`, `diagonal_inputs`, `thirty_sessions`, `child`, `time_case`, `table`, `main`

### `scripts/checks/write_epoch_register_doc.py`

Regenerate the parts of ``docs/epoch_register.md`` that mirror the register.

`rule`, `reason_codes`, `counts`, `entries`, `render`, `main`

### `scripts/checks/write_pipeline_map.py`

Generate the symbol-anchored regression pipeline code map.

`render`, `main`

### `scripts/checks/write_regression_reference.py`

Write the shared regression fitter's reference outputs, the fixtures its tests compare it with.

`group_text`, `main`

### `scripts/detection/sweep_memoryless_controls.py`

What each detector does with activity that is not one clean replay.

`main`

### `scripts/detector_comparison/_report.py`

What the two detection-comparison reports share.

`caption_with_pending`, `read_run`, `with_pending`, `per_session`

### `scripts/detector_comparison/add_state_shares.py`

Add each compared event's Local, No-Spike, non-local and uncertain shares to an event features run.

`shares_path`, `epoch_state_shares`, `main`

### `scripts/detector_comparison/measure_exposure_in_well_visits.py`

Measure each epoch's non-local detector exposure, and its part inside the well visits.

`main`

### `scripts/detector_comparison/report_event_features.py`

Report one event features run: its features per session and per animal.

`distribution`, `epoch_status`, `context_by_session`, `feature_tables`, `missing_by_session`, `never_missing`, `with_spikes_per_row`, `evidence_coverage_by_session`, `rejection_by_session`, `rejection_by_animal`, `memoryless_cohort_by_session`, `comparator_only_events`, `comparator_only_table`, `stratum_labels`, `report_tables`, `draw_figures`, `write_report`, `main`

### `scripts/detector_comparison/report_inventory_comparison.py`

Report one inventory comparison run: its counts per session and per animal.

`epoch_status`, `oriented_pairs`, `match_strength_by_session`, `match_strength_by_animal`, `swr_matrix_by_animal`, `matrix_population`, `paired_labels_by_session`, `definition_disagreement_by_session`, `labels_by_animal`, `report_tables`, `draw_figures`, `write_report`, `main`

### `scripts/detector_comparison/run_event_features.py`

Event features of every compared event, one epoch per task.

`memoryless_input_mismatch`, `epoch_tables`, `run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/detector_comparison/run_inventory_comparison.py`

Compare the replay-detection inventories, one epoch at a time.

`bounds_mismatch`, `run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/detector_comparison/sweep_memoryless_heldout.py`

Does each detector's content reproduce in cells it never saw?

`main`

### `scripts/event_evidence/_per_event_run.py`

What the per-event runners share: their arguments, the canonical event table, their input records, an epoch's decode inputs, the CPU and GPU worker pools, and the epoch loop that writes each epoch's record and gathers the run's manifest (``runs.epoch_records``).

`event_table_path`, `file_input`, `trials_input`, `run_input`, `restriction_bin_columns`, `participation_input`, `decode_time`, `add_run_arguments`, `select_epochs`, `add_cpu_arguments`, `cpu_pool`, `add_restriction_dir_argument`, `restriction_run_dir`, `add_bin_facts_dir_argument`, `bin_facts_run_dir`, `use_gpu`, `add_gpu_arguments`, `gpu_pool`, `EpochInputs`, `epoch_inputs`, `run`

### `scripts/event_evidence/analyze_event_spike_evidence.py`

Spike-evidence reality analysis for non-SWR non-local events.

`find_sessions`, `load_marks`, `events_with_map_in_left_out_bins`, `analyze_session`, `render_session_figures`, `summarize`, `per_animal_medians`, `main`

### `scripts/event_evidence/detect_heldout_events.py`

Non-local events detected from held-out data, for Figure 2's panel j.

`read_raw_frame`, `run_epoch`, `main`

### `scripts/event_evidence/measure_bin_facts.py`

Each decode bin's spikes over every tetrode, whether it is inside a well visit, and whether SWR detection was observed there.

`run_epoch`, `main`

### `scripts/event_evidence/measure_event_participation.py`

Tetrode participation and spike rate of each non-local event, against Local rest.

`epoch_events`, `load_spike_times`, `epoch_table`, `run_epoch`, `main`

### `scripts/event_evidence/run_state_evidence.py`

Held-out spike evidence for each decoder state, on every canonical HPC decode.

`caveats`, `require_cpu`, `decode_files`, `decode_file_stats`, `reuse_reason`, `canonical_epochs`, `stored_log_likelihood`, `relative_error`, `output_paths`, `LabelSet`, `label_probabilities`, `checked_halves`, `time_held_out_record`, `epoch_table`, `label_set_table`, `run_settings`, `run_epoch`, `run_epochs`, `figure_bouts`, `figure_calibration`, `figure_silence`, `write_csv`, `readme`, `summarize`, `build_parser`, `resummarize`, `main`

### `scripts/event_evidence/score_event_likelihood_advantage.py`

Spike likelihood at decoded and actual positions, for every canonical non-local event.

`epoch_events`, `epoch_scores`, `run_epoch`, `main`

### `scripts/event_evidence/score_nonlocal_restriction.py`

Per-bin scores of the four non-local restriction models on every analyzed epoch.

`fit_settings`, `current_epoch_inputs`, `stored_record`, `run_epoch`, `main`

### `scripts/event_evidence/score_tetrode_holdout.py`

Held-out tetrode score of every canonical non-local event and its Local-rest control.

`run_epoch`, `main`

### `scripts/event_evidence/split_state_evidence_by_swr.py`

Held-out spike evidence of Non-Local bouts, split by SWR coupling.

`label_epoch`, `main`

### `scripts/event_evidence/sum_nonlocal_restriction_windows.py`

The non-local restriction scores summed over the canonical events and their controls.

`run_epoch`, `check_holdout_inputs`, `event_table_note`, `main`

### `scripts/event_evidence/summarize_state_calibration_in_visits.py`

Summarize the held-out state calibration over the immobile windows inside the well visits.

`epoch_windows`, `main`

### `scripts/event_properties/_epoch_counts.py`

The skeleton the per-epoch counts runners share.

`run`

### `scripts/event_properties/bootstrap_event_properties.py`

Bootstrap the SWR against non-SWR property contrasts: class medians, their difference, and the duration-matched difference.

`load_events`, `main`

### `scripts/event_properties/measure_brain_state_reference.py`

Measure each epoch's theta, ripple and MUA levels during running and during quiet rest.

`main`

### `scripts/event_properties/measure_content_along_arms.py`

Place every event time bin's content on its arm of the track.

`measure_epoch`, `main`

### `scripts/event_properties/measure_content_mass_along_arms.py`

Place every event's posterior mass on the arms of the track.

`measure_epoch`, `main`

### `scripts/event_properties/measure_content_place_rate.py`

The rank of the tetrodes' summed rate at each non-local event's decoded place.

`run_epoch`, `main`

### `scripts/event_properties/measure_event_gamma.py`

Measure slow- and fast-gamma power during each non-local event, and during running and quiet rest.

`out_dir`, `epoch_gamma`, `epochs_to_measure`, `main`

### `scripts/event_properties/measure_event_speed.py`

Measure how fast each event's content moves along the track, two ways.

`measure_epoch`, `main`

### `scripts/event_properties/measure_event_start_and_rest_theta.py`

Measure each event's start distance and the theta-like share of duration-matched quiet rest.

`measure_epoch`, `main`

### `scripts/event_properties/measure_gamma_trigger_windows.py`

Store each epoch's slow- and fast-gamma windows around event starts.

`measure`, `main`

### `scripts/event_properties/measure_nonlocal_by_signal.py`

Count each epoch's immobile time bins by ripple power, by MUA and by non-local probability.

`measure`, `main`

### `scripts/event_properties/measure_ripple_class_structure.py`

One class or two: do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power?

`out_dir`, `measure_epoch`, `epoch_identifier`, `run_measure`, `load_events`, `distribution_simulation`, `plot_distributions`, `step_simulation`, `plot_property`, `spot_check_events`, `plot_spot_checks`, `run_analyze`, `main`

### `scripts/event_properties/measure_state_by_signal.py`

Count each epoch's immobile time bins by ripple power, by MUA and by decoder state.

`measure`, `main`

### `scripts/event_properties/measure_trigger_windows.py`

Store each epoch's signal windows around event starts and No-Spike starts.

`measure`, `main`

### `scripts/event_properties/sweep_event_rule.py`

Count the non-local events, and those with no SWR, at other settings of the event rule.

`check_rule_counts`, `main`

### `scripts/pfc/calibrate_pfc_kernel_timing.py`

What the mPFC kernel estimator does to the timing and size of a known response.

`parse_arguments`, `main`

### `scripts/pfc/check_pfc_ridge_lambda0.py`

Check that the penalized solver reproduces maximum likelihood at lambda = 0.

`audited_basis`, `audited_designs`, `rebuild_session`, `compare_session`, `build_report`, `main`

### `scripts/pfc/compare_pfc_cohorts.py`

Write the before/after audit of the mPFC unit-GLM stop cohort.

`read_sidecars`, `runner_code`, `provenance_table`, `bundle_sessions`, `session_cohort_table`, `coverage_summary`, `alignment_prose`, `gate_counts`, `significance_table`, `population_comparison`, `try_read_sidecars`, `same_events_precondition`, `event_count_agreement`, `shared_statistic_differences`, `matched_control_arrays`, `matched_control_significance`, `fitter_table`, `session_fit_counts_table`, `worker_time_table`, `curves_lacking_shrinkage_columns`, `peak_shrinkage`, `shrinkage_table`, `implied_prior_per_lag`, `empirical_bayes_sigma`, `heldout_fraction_table`, `restrict_to_sessions`, `legacy_fdr_table`, `separated_column_table`, `engagement_overlap_table`, `null_window_table`, `fold_spread_table`, `sigma_sensitivity_table`, `estimator_provenance_table`, `rerun_sections`, `build_report`, `geometry_section`, `build_estimator_report`, `main`

### `scripts/pfc/compare_pfc_event_set_bundles.py`

Does an extended-event-set mPFC bundle reproduce the canonical bundle where they overlap?

`compare_session`, `main`

### `scripts/pfc/compare_pfc_fitters.py`

Write the equivalence audit of the batched JAX fitter against statsmodels.

`bundle_stems`, `load_bundle`, `compare_statistics`, `compare_modulations`, `compare_diagnostics`, `parse_time_file`, `build_report`, `main`

### `scripts/pfc/compare_pfc_marked_family_trees.py`

How much do two marked-family bundle trees differ for the same sessions and models?

`compare_pair`, `main`

### `scripts/pfc/diagnose_pfc_event_definition.py`

Compare the PFC path's old, run-time event definition against the canonical one.

`build_old_event_sets`, `total_overlap_seconds`, `match_by_overlap`, `build_comparison`, `get_command_line_arguments`, `main`

### `scripts/pfc/measure_pfc_mark_context.py`

What the marked-kernel content mark is entangled with, session by session.

`load_current_arm_marks`, `group_context_table`, `summarize`, `build_report`, `main`

### `scripts/pfc/measure_pfc_null_geometry.py`

What the mPFC held-out null's windows look like, beside the real events.

`read_sidecar`, `spacing_summary`, `draw_spacing_summary`, `session_window_sets`, `spacing_section`, `overlap_section`, `non_positive_section`, `excluded_section`, `main`

### `scripts/pfc/part4_rate_threshold_sensitivity.py`

How much do Part 4's mPFC values depend on the firing-rate gate?

`gate_values`, `spikes_on_fitted_bins`, `raw_units`, `funnel`, `band_rows`, `main`

### `scripts/pfc/run_pfc_marked_kernels.py`

Fit content-marked mPFC replay kernels on the canonical at-well cohort.

`marked_artifact_path`, `marked_companion_paths`, `build_fit_contract`, `run_analysis`, `get_command_line_arguments`, `main`

### `scripts/pfc/run_pfc_marked_model_family.py`

Fit the recommended descriptive mPFC marked-kernel model family.

`available_marked_classes`, `model_slope_seed`, `resolve_model_names`, `family_artifact_path`, `family_companion_paths`, `build_fit_contract`, `run_analysis`, `get_command_line_arguments`, `main`

### `scripts/pfc/run_pfc_stop_context.py`

Stop-level context of the mPFC replay response, pooled across sessions (Part 4).

`default_output_dir`, `bundle_path`, `pfc_left_out`, `selected_sessions`, `current_table_hashes`, `cached_is_current`, `assemble`, `unit_table`, `fit`, `get_command_line_arguments`, `main`

### `scripts/pfc/summarize_pfc_marked_family.py`

Population summary of the mPFC marked-model family bundles.

`MixedContractError`, `load_bundles`, `joint_versus_marginal`, `plot_model`, `build_report`, `main`

### `scripts/workflows/run_refits.py`

Rerun the CPU model fits and the figures that read them, in dependency order.

`Run`, `select`, `missing_prerequisites`, `run_env`, `schedule`, `sidecar_times`, `written_artifacts`, `fit_roots`, `check_provenance`, `print_plan`, `main`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/evidence.py`

Held-out evidence of every window, by tetrode half (see the package notes).

`held_out_evidence`, `window_evidence`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/io.py`

Code versions and the decode's stamp, shared by the state-evidence runners.

`code_version`, `saved_decode_masks`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/summary.py`

Summary statistics of the per-window table, over epochs nested in animals.

`probability_bin_center`, `sign_flip_p`, `stratified_bootstrap_ci`, `ols_slope_ci`, `epoch_summaries`, `epoch_summary_kind`, `epoch_slopes`, `nested_intervals`, `animal_step`, `AnimalTTest`, `animal_t_test`, `paired_bouts`, `bout_animal_summaries`, `bout_statistics`, `calibration_statistics`, `rate_calibration`, `coordinated_silence`, `summarize_state_evidence`, `split_non_local_by_swr`, `calibration_windows_in_well_visits`, `mark_bouts_in_well_visits`, `bout_visit_counts`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/terms.py`

Per-tetrode likelihood terms, and the encodings and decode files they come from.

`load_detector`, `encoding_inputs`, `load_encoding`, `encoding_comparison`, `event_likelihood`, `nearest_interior_bins`, `interior_bin_mask`, `subnormal_occupancy_bin_mask`, `TetrodeTerms`, `per_tetrode_terms`, `time_folds`, `training_spike_bins`, `running_only_masks`, `spikes_in_bins`, `load_marks_and_training_mask`, `refit_encoding`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/windows.py`

Speed regimes and the windows scored: bouts, matched windows, calibration windows.

`keyed_rng`, `regimes`, `analyzed_regimes`, `state_bouts`, `matched_windows`, `calibration_windows`, `build_windows`, `event_bins`, `epoch_windows`, `tetrode_halves`, `null_partners`, `window_folds`

### `src/continuum_swr_replay/analysis/replay_models/content/fit_outputs.py`

Where content-ladder fits land, and how their numbers are read.

`resolve_contfrag_paths`, `canonical_output_subdir`, `canonical_output_subdirs`, `partial_ladder_subdir`, `belief_chain_output_subdir`, `scale_label`, `frame_estimator`

### `src/continuum_swr_replay/decoding/files.py`

The one naming rule for a decode's files.

`non_local_threshold_percent`, `data_over_time_suffix`, `DecodePaths`, `decode_paths`, `epoch_identifier_of`, `results_exist`

### `src/continuum_swr_replay/decoding/identifiers.py`

The epoch identifier: how a decode is named, built and read back.

`TrainingType`, `nwb_file_name`, `nwb_stem`, `session_name`, `parse_session_name`, `parse_epoch_name`, `parse_nwb_filename`, `EpochKey`, `format_epoch_identifier`, `decode_identifier`, `parse_epoch_identifier`

### `src/continuum_swr_replay/decoding/results.py`

The one reader of a decode's ``{epoch_identifier}_results.nc``, and of the clusterless detector it saved beside it (:func:`load_saved_detector`); :func:`load_results` reads an epoch's saved decode back whole: its results, fitted detector and environment.

`open_results`, `load_saved_detector`, `load_results`

### `src/continuum_swr_replay/tables/io.py`

On-disk format for the canonical analysis tables.

`umask_file_mode`, `publish_canonical`, `parquet_path`, `resolved_table_path`, `write_table`, `write_atomically`, `read_table`, `read_attrs`, `table_exists`

### `src/continuum_swr_replay/tables/parity.py`

Keyed table-to-table parity checks shared across the pipeline.

`diff_table`, `compare_table_roots`

### `src/continuum_swr_replay/tables/versions.py`

Centralized schema/version literals for the covariate pipeline.

`assert_versions_compatible`

## Unassigned

Modules under a mapped root that no stage pattern claims. A module landing here means `write_pipeline_map.py` needs a stage rule, not that the module is unused.

### `scripts/replay_models/choice/run_retrospective_alignment.py`

Stage 5B: per-session retrospective replay-content alignment.

`fit_input_paths`, `main`

### `scripts/replay_models/choice/run_stay_leave.py`

Stage 6: replay content × reward outcome → behavioral change.

`fit_input_paths`, `summary_path`, `fit_path`, `write_summary_provenance`, `log_cross_session_role_summary`, `main`

### `scripts/replay_models/content/analyze_content_occupancy.py`

Content occupancy of non-local events — where the decoded activity represents.

`find_sessions`, `session_content_distances`, `arm_occupancy`, `analyze`, `group_shares`, `render`, `main`

### `scripts/replay_models/content/analyze_uncertainty_content.py`

Build trial-level reward-belief uncertainty/replay-content results.

`mu_inputs`, `build_parser`, `resolve_models_dir`, `main`

### `scripts/replay_models/content/assess_content_series.py`

Assess the stored fits of a content series run: the held-out comparison and the goodness-of-fit checks.

`main`

### `scripts/replay_models/content/compare_content_estimators.py`

Fit three replay-CONTENT estimators on one at-well cohort and compare them.

`log_phi_figure_rung`, `plot_coefficient_agreement`, `plot_log_phi_by_session`, `write_caption`, `main`

### `scripts/replay_models/content/compare_event_source_models.py`

Run the replay-content analysis suite on one event source and save fits.

`run_switch_aligned`, `main`

### `scripts/replay_models/content/fit_content_series.py`

Fit the models of the content series, and store the fits.

`make_plan`, `cohort_piece`, `main`

### `scripts/replay_models/content/fit_replay_content_models.py`

Fit the replay content model hierarchy on pre-computed data.

`content_fit_inputs`, `print_model_results`, `format_comparison_table`, `run_content_fit`, `main`

### `scripts/replay_models/content/fit_swr_contrast_content.py`

Fit the beta-bernoulli replay-CONTENT ladder (arm + patch), is_swr version.

`main`

### `scripts/replay_models/content/generate_replay_content_figures.py`

Generate all figures for the replay content analysis.

`bundle_dir`, `all_models_input_paths`, `output_dir`, `build_parser`, `main`

### `scripts/replay_models/content/quantify_swr_overlap_geometry.py`

Quantify the non-local/SWR overlap sub-cases on real data.

`quantify_session`, `print_report`, `main`

### `scripts/replay_models/content/read_content_series.py`

Read the stored fits of a content series run: the unit tables and the readings over units, without a new fit.

`reading_tables`, `fitted_share_tables`, `event_shares`, `rate_tables`, `session_bins`, `bins_source`, `rates_piece`, `rate_summaries`, `summaries`, `model_comparisons`, `main`

### `scripts/replay_models/coupling/fit_swr_power_model.py`

Per-event SWR-coupling strength (ripple power) vs behavioral covariates.

`build_parser`, `main`

### `scripts/replay_models/mpfc/_mpfc_run.py`

Not a script: what the mPFC series' family in the shared series runner (``scripts/replay_models/rate/_rate_series_run.py``, ``FAMILIES["mpfc"]``) needs beside its entry: its pieces, where its outputs are, its real inputs and the prepared day a worker keeps; imported by the entry (its pieces) and by ``fit_mpfc_series.py``, ``read_mpfc_series.py`` and ``assess_mpfc_series.py``.

`days`, `day_keys`, `planned_parent`, `heldout_full_models`, `heldout_full_parent`, `depends_on`, `pieces`, `cohort_path`, `cohort_file`, `truth_files`, `truth_path`, `fit_path`, `heldout_full_fit_path`, `prepared_day`, `Inputs`, `source_record`, `real_day_rows`, `load_inputs`, `inputs`, `fit_settings`

### `scripts/replay_models/mpfc/assess_mpfc_series.py`

Assess the stored fits of an mPFC series run: the held-out comparison and the goodness-of-fit checks.

`heldout_full_fit_piece`, `heldout_piece`, `heldout_tables`, `heldout_days_read`, `heldout_summary_piece`, `with_design`, `check_tables`, `checks_piece`, `checks_summary_tables`, `checks_summary_piece`, `main`

### `scripts/replay_models/mpfc/fit_mpfc_series.py`

Fit the models of the mPFC series, and store the fits.

`plan_parser`, `planned_days`, `search_settings`, `make_plan`, `cell_choice`, `cohort_piece`, `fit_piece`, `main`

### `scripts/replay_models/mpfc/read_mpfc_series.py`

Read the stored fits of an mPFC series run: the per-cell readings and the readings over cells, days and animals, without a new fit.

`read_piece`, `truth_of`, `truth_tables`, `cell_counts`, `summarize_piece`, `main`

### `scripts/replay_models/rate/_rate_series_run.py`

Not a script: the run folder, the pieces and the response switch that the rate series runner's scripts share (``fit_rate_series.py``, ``read_rate_series.py``, ``assess_rate_series.py``, ``launch_rate_series.py``), and the content series runner's (``scripts/replay_models/content/``) with them: a plan names its family (:data:`FAMILIES`), which sets its stages, its models, its simulated scenarios and its root; everything else is the same code.

`Response`, `require_response_allowed`, `truth_path`, `models_of`, `write_pickle`, `Family`, `animal_truth`, `no_dependency`, `heldout_parents`, `lazy`, `stage_scripts`, `fit_statuses`, `read_cohort`, `design_cohort`, `rate_fit`, `content_fit`, `content_fit_family`, `save_content_fit`, `load_content_fit`, `safe`, `Plan`, `analyzed_sessions`, `run_folder`, `plan_path`, `write_plan`, `read_plan`, `code_state`, `require_code`, `Piece`, `pieces`, `summarize_checks`, `cohort_path`, `fit_path`, `status_path`, `claim_path`, `claim_alive`, `clear_claims`, `write_parquet`, `without_labels`, `input_hashes`, `check_inputs`, `setup_device`, `record_output`, `provenance`, `remove_outputs`, `finished`, `SourceNotReady`, `require_source`, `planned_sources`, `completeness`, `gathered`, `run_stage`, `manifest`, `heldout_tag`, `tag_models`, `tag_penalties`, `tag_folds`, `write_tag_models`, `read_tag_models`, `plan_parser`, `make_plan`, `run_admin`, `stage_parser`, `add_heldout_arguments`, `heldout_settings`, `heldout_full_fit_pieces`, `heldout_full_fit_path`, `heldout_full_fit_piece`, `heldout_full_fits`, `heldout_piece`, `heldout_units_read`, `heldout_summary_piece`, `require_planned_models`, `start_stage`, `require_collinearity_allowed`, `fit_piece`, `write_tables`, `write_cohort`, `read_piece`, `write_summaries`, `summarize_piece`, `checks_piece`, `checks_summary_piece`, `command_parser`, `stage_main`, `exit_on_failure`

### `scripts/replay_models/rate/assess_rate_series.py`

Assess the stored fits of a rate series run: the held-out comparison and the goodness-of-fit checks.

`main`

### `scripts/replay_models/rate/check_visit_covariate_collinearity.py`

The collinearity gate of the rate series' covariates, on the analyzed visits.

`input_paths`, `output_paths`, `session_visits`, `add_products`, `missing_by_reason`, `gate_tables`, `main`

### `scripts/replay_models/rate/describe_visit_clocks.py`

Model-free event-start rates on the three visit clocks, per kind and animal.

`input_paths`, `output_path`, `session_port_experiences`, `session_bins`, `main`

### `scripts/replay_models/rate/fit_rate_series.py`

Fit the models of the visit rate series, and store the fits.

`make_plan`, `cohort_piece`, `simulated_cohort_piece`, `write_cohorts`, `main`

### `scripts/replay_models/rate/launch_rate_series.py`

Run the stages of a rate series run in tmux, with many workers.

`parser`, `heldout_options`, `stage_tag`, `allocator`, `room_needed`, `n_workers`, `worker_commands`, `driver`, `main`

### `scripts/replay_models/rate/read_rate_series.py`

Read the stored fits of a rate series run: the unit tables and the readings over units, without a new fit.

`reading_tables`, `drop_table`, `rates_piece`, `summaries`, `main`

### `src/continuum_swr_replay/analysis/event_tables/visit_context.py`

Where an event or a stop lies relative to the well visits.

`window_visit_context`, `visit_context_of_samples`, `visit_intervals`, `stop_visit_columns`, `event_visit_columns`, `assign_visit_current_arm`

### `src/continuum_swr_replay/analysis/replay_models/coefficient_statistics.py`

Across-session summaries of what the per-session fits wrote.

`fit_rows`, `require_one_fit_per_session`, `coefficient_statistics`, `coefficient_family_statistics`, `animal_median_bootstrap`, `gated_coefficient_statistics`, `paired_coefficient_statistics`, `gated_coefficient_difference_statistics`, `aic_difference_statistics`, `group_range`

### `src/continuum_swr_replay/analysis/replay_models/common_cohort.py`

Fit a block of models per session on one frozen complete-case cohort.

`predictor_union`, `block_required_columns`, `block_table_name`, `hash_unit_ids`, `freeze_session_cohort`, `fit_per_session_common_cohort`, `assert_ladder_timing`

### `src/continuum_swr_replay/analysis/replay_models/content/cohort.py`

The events a content ladder is fit on, and where the others went.

`prepare_canonical_fit_request`, `CohortSelection`, `select_content_cohort`, `zero_response_event_ids`, `content_cohort_record`, `ContrastFitCohort`, `contrast_fit_cohort`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series.py`

The content series: which arms a non-local event represents, one model for each question.

`ContentModel`, `length_adjusted`, `model_term_pairs`, `model_terms`, `refuse_event_level_columns`, `reference_arms`, `build_content_design`, `assign_roles`, `check_candidates`, `session_rows`, `ContentCohort`, `arm_reward_lags`, `arm_visit_lags`, `left_patch_of`, `content_rows`, `previous_event_shares`, `with_previous_events`, `leave_out_not_at_risk`, `FittedCohort`, `fitted_cohort`, `reference_log_duration`, `within_event_deviation`, `value_within_event`, `event_columns`, `unit_rows`, `recency_grid_cells`, `axis_counts`, `ContentSeriesFit`, `fit_content_series`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series_checks.py`

The goodness-of-fit checks of a fitted model of the content series.

`fitted_rows`, `clustered_ratio`, `CellAxis`, `residual_axes`, `cell_differences`, `calibration`, `dispersion`, `event_dependence`, `successive_overlap`, `summarize_successive_overlap`, `pair_class`, `arm_dependence`, `ContentChecks`, `content_checks`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series_comparison.py`

The held-out log likelihood of the models of the content series, and the gains.

`compared_models`, `event_folds`, `score_events`, `heldout_scores`, `heldout_gains`, `gain_summary`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series_noise.py`

The noise of the content series' simulated shares, calibrated to the real events' concentration.

`NoiseParameters`, `n_bins`, `draw_shares`, `length_bin_labels`, `concentration_statistics`, `concentration_sd`, `calibrate_noise`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series_simulation.py`

A simulated response for the content series: each event's nine shares drawn on the real rows from a planted truth.

`arrival_curve`, `leaving_curve`, `Scenario`, `AnimalContext`, `animal_context`, `term_values`, `linear_predictor`, `expected_shares`, `visit_deviation`, `draw_response`, `truth_table`

### `src/continuum_swr_replay/analysis/replay_models/content/content_series_statistics.py`

The content series' values and curves, per unit of the fit and over units.

`unit_estimands`, `day_levels`, `clock_curves`, `current_arm_clock_rows`, `current_arm_clock_curves`, `reward_effect_rows`, `reward_effect_curves`, `drift_curves`, `value_curves`, `lag_curves`, `familiarity_curves`, `recency_curves`, `count_effect_curves`, `compare_models`

### `src/continuum_swr_replay/analysis/replay_models/content/content_statistics.py`

Summary statistics of what the non-local events represent.

`trunk_shares`, `trunk_share_statistics`, `current_patch_trunk_fraction`, `event_length_statistics`, `concentration_contrast_statistics`

### `src/continuum_swr_replay/analysis/replay_models/content/estimator_comparison.py`

How three content estimators agree, fit on one shared event set per session.

`se_ratio_column`, `estimator_rows`, `attach_delta_aic`, `unidentified_rows`, `identified_rows`, `n_unpaired_triples`, `wide_by_estimator`, `summarize_estimators`, `bootstrap_animals`, `n_fits_delta_aic_row_mismatch`, `ComparisonResult`, `shared_session_rows`, `drop_undefined_concentration`, `run_comparison`

### `src/continuum_swr_replay/analysis/replay_models/content/plain_shares.py`

Observed content shares over a visit's clocks: the model-free companion of the reward-effect curve.

`arm_classes`, `event_class_shares`, `share_cells`, `observed_shares`, `summarize_observed_shares`, `first_cell_ends`, `merge_first_cells`, `stacked_class_shares`, `mean_class_arms`, `even_class_share`, `drawn_first_cell_ends`, `merge_drawn_first_cells`, `class_share_in_cell`, `recency_cells`, `observed_recency_shares`, `summarize_observed_recency_shares`, `previous_arm_ratio`, `summarize_previous_arm_ratio`

### `src/continuum_swr_replay/analysis/replay_models/content/session_fits.py`

Fit the content rungs on every session of a cohort.

`fit_model_per_session`, `fit_conditional_logit_robustness`, `resolve_concentration_cols`, `fit_contrast_session`, `fit_contrast_ladder`, `fit_n_categories`, `fit_content_ladder`, `patch_models_for_source`, `patch_switch_models_for_source`, `fit_patch_hierarchy`, `fit_patch_switch`

### `src/continuum_swr_replay/analysis/replay_models/coupling/swr_power.py`

The per-event SWR-power model: an event's ripple power against the behavioral covariates.

`post_outcome_masks`, `balanced_post_outcome_selection`, `gate_events_after_outcome`, `fit_power_model`, `power_distribution_statistics`, `duration_power_correlation`, `assemble_power_frame`, `power_cohort_records`

### `src/continuum_swr_replay/analysis/replay_models/declared_tests.py`

The two kinds of non-local event and their difference.

_No module-level public symbols._

### `src/continuum_swr_replay/analysis/replay_models/fit_by.py`

The units every behavior model is fitted at: one declaration.

_No module-level public symbols._

### `src/continuum_swr_replay/analysis/replay_models/fit_comparability.py`

Which sessions of a rung pair can be compared by an information criterion.

`why_not_comparable`, `pair_rung_fits`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/event_rasters.py`

One mPFC cell's spikes around the events of a set, event by event: what Figure 7's example rasters draw (``scripts/figures/generate_figure07.py``).

`EventRaster`, `silent_epochs`, `rows_in_cell_fit`, `cell_fit_slices`, `event_raster`, `events_reaching_by_epoch`, `lag_rates`, `fitted_lag_rate`, `joined_lag_rates`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/example_cells.py`

Which mPFC cells Figure 7 shows, by a stated rule (the draft, ``scripts/figures/generate_figure07.py``): the example cells of panel a and the gallery of candidates, and the order of the cells in the images of panel b.

`cell_patterns`, `candidates`, `image_order`, `ripple_patterns`, `ripple_candidates`, `ripple_pattern_counts`, `response_strength`, `strong_eligibility`, `strong_groups`, `strong_columns`, `strong_examples`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_rows.py`

The rows, the cells and the event sets of the mPFC series, for one recording day.

`day_of`, `row_centers`, `epoch_codes`, `event_epochs`, `day_cells`, `spike_counts`, `history_lags`, `lead_in_bins`, `epoch_rows`, `nonlocal_event_sets`, `lfp_event_sets`, `swr_at_lfp_start`, `EpochInputs`, `DayRows`, `keep_rows`, `day_rows`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series.py`

The mPFC series: one Poisson model per cell and recording day, one model for each question.

`lag_cells`, `start_column_of`, `kernel_basis`, `penalty_eigenbasis`, `own_basis`, `KernelTerm`, `OwnHistoryTerm`, `kernel_key`, `default_settings`, `MpfcModel`, `on_base`, `model_of`, `model_terms`, `KernelColumns`, `kernel_pairs`, `centered_weights`, `kernel_columns`, `OwnHistory`, `PreparedDay`, `prepare_day`, `DayDesign`, `build_day_design`, `RowsAt`, `design_at`, `baseline_columns`, `DaySearch`, `DayFit`, `fit_day`, `fit_key`, `kernel_curves`, `kernel_difference_curves`, `own_history_curves`, `clock_curves`, `simple_values`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series_checks.py`

The goodness of fit of a day fit of the mPFC series.

`nearest_event_lags`, `Axis`, `day_axes`, `own_lag_axis`, `cell_rows`, `expected_counts`, `residual_table`, `time_rescaling`, `DayChecks`, `day_checks`, `check_values`, `residual_curves`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series_comparison.py`

The held-out comparison of the mPFC series' models: per cell, on blocks of visits.

`model_named`, `comparison_table`, `models_of`, `compared_models`, `day_folds`, `fold_boundary_counts`, `event_window`, `heldout_scores`, `progress_line`, `refused_cells`, `heldout_gains`, `day_gains`, `animal_gains`, `gain_summary`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series_io.py`

What the mPFC series' runner stores and reads: the cells a run fits, the stored day fits, the reading tables of one fit, the summaries of a run, and the readings joined to their planted truth, and the held-out summary of a cross-validation run.

`CellChoice`, `cell_rates_hz`, `choose_cells`, `given_cells`, `subset_cells`, `stored_fit`, `save_day_fit`, `load_day_fit`, `cell_table`, `penalty_table`, `design_table`, `reading_tables`, `summary_tables`, `cell_truth`, `population_truth`, `response_truth`, `heldout_summary`, `heldout_comparison`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series_simulation.py`

A simulated response for the mPFC series: each cell's spikes drawn on the real rows of a recording day from a planted truth.

`OwnHistoryShape`, `Nuisance`, `PlantedResponse`, `Scenario`, `spike_uniforms`, `lead_in_uniforms`, `ResponseCells`, `PlantedDay`, `plant_day`, `log_rate_without_history`, `poisson_quantile`, `HistorySupport`, `history_support`, `forward_counts`, `SimulatedDay`, `draw_response`, `TruthTables`, `truth_table`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/mpfc_series_statistics.py`

The readings of the mPFC series over cells, recording days and animals.

`cell_curves_by_day`, `cell_sd_by_day`, `responding_cells`, `responding_share_by_day`, `peak_of_curve`, `peak_times`, `peak_times_by_day`, `weighted_term`, `kind_similarity_by_day`, `peak_time_histogram`, `kernel_resemblance`, `cell_values_by_day`, `penalty_states_by_day`, `curves_over_animals`, `values_over_animals`, `spread_of_days`, `beside_variants`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/plain_responses.py`

Observed firing around the events, with nothing fitted: the model-free companion of the mPFC series' kernels.

`MatchedWindows`, `matched_windows`, `event_states`, `peri_event_rates`, `plain_differences`, `plain_curves`, `theta_phase_modulation`

### `src/continuum_swr_replay/analysis/replay_models/rate/content_weighted_rates.py`

Content-weighted rates: the observed event rate split by what the events represent.

`match_events_to_bins`, `content_weighted_rates`, `summarize_content_weighted_rates`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_history.py`

The event-history terms of the visit rate series (``B5``, ``B6``).

`lag_lists`, `flat`, `on_axis`, `with_empty_history`, `history_columns`, `history_smooth`, `history_cells`, `past_event_ends`, `first_of_each_end`, `history_counts`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_kind_model.py`

The kind given an event: a Bernoulli model of SWR against No SWR.

`kind_cohort_rows`, `kind_cohort_from`, `kind_axis_counts`, `support_actions`, `fit_event_kind`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_rasters.py`

Event rasters of the rate series' rows: each well visit's events, the way spike rasters are drawn, and the visits pooled into a density image (the lead, 2026-12-02: "a raster plot like representation ...

`visit_events`, `pool_density`, `choose_example_session`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_rule_drop.py`

The drop of the rate before leaving that the event rule alone gives.

`bin_rooms`, `event_durations`, `lost_share`, `expected_drop`, `drop_over_animals`, `drop_contrast`

### `src/continuum_swr_replay/analysis/replay_models/rate/forward_draw.py`

Non-local events of the two kinds drawn forward in time, on the decode's 2 ms grid, with history and a shared risk set.

`Planted`, `band_kernel`, `lognormal_duration`, `quantile_duration`, `draw_events`

### `src/continuum_swr_replay/analysis/replay_models/rate/model_checks.py`

Point-process checks of a fitted event-rate model, on a generic bin frame.

`grid_hazard`, `rescaled_intervals`, `rescaled_autocorrelation`, `time_rescaling_check`, `cumulative_residuals`, `binned_residuals`, `isi_autocorrelation_window`

### `src/continuum_swr_replay/analysis/replay_models/rate/plain_rates.py`

Plain rates of each kind: events per at-risk second inside the well visits.

`session_counts`, `plain_rates`, `summarize_plain_rates`, `no_rate_reasons`, `with_rates`, `axis_cells`, `bin_cells`, `cell_totals`, `observed_rates`, `summarize_observed_rates`, `window_rates`, `cell_rate_ratios`, `visits_at_risk_shares`

### `src/continuum_swr_replay/analysis/replay_models/rate/rate_series_comparison.py`

The held-out log likelihood of the models of the rate series, and the gains.

`select_terms`, `compared_models`, `score_rows`, `heldout_rows`, `heldout_gains`, `gain_summary`

### `src/continuum_swr_replay/analysis/replay_models/rate/series_checks.py`

The goodness-of-fit checks of a fitted model of the visit rate series.

`SeriesChecks`, `fitted_bins`, `ResidualAxis`, `residual_axes`, `residual_table`, `series_checks`

### `src/continuum_swr_replay/analysis/replay_models/rate/series_io.py`

What a runner of the visit rate series needs beside the models: a fit on disk, and the rows of the kind model from the two kinds' cohort rows.

`family_digest`, `FitFamily`, `models_digest`, `records_path`, `save_fit`, `load_fit`

### `src/continuum_swr_replay/analysis/replay_models/rate/simulated_response.py`

A simulated response for the rate series: events of both kinds drawn forward in time on the real visits, with a planted truth.

`arrival_curve`, `history_kernel`, `history_kernel_roughness`, `Scenario`, `Scales`, `scales_of`, `planted_log_ratio`, `visit_term_rng`, `visit_rng`, `step_log_ratio`, `draw_session`, `table_events`, `truth_table`, `simulated_cohort`

### `src/continuum_swr_replay/analysis/replay_models/rate/stop_statistics.py`

How long the animal stays immobile at a stop, by the outcome of its trial.

`dwell_statistics`, `still_immobile_fraction`

### `src/continuum_swr_replay/analysis/replay_models/rate/validation_measures.py`

The measures of the rate series' validation, read from stored data sets.

`wilson`, `run_record`, `has_data`, `unit_readings`, `with_truth`, `per_curve`, `exclusion`, `recovery`, `along_axis`, `no_value`, `over_animals`, `over_animals_measures`, `tables`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_clock_curves.py`

Model-free event-start rates on the three visit clocks, and how stops end.

`visit_clock_rate_curves`, `stop_end_kind_counts`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_covariate_gate.py`

The collinearity gate of the rate series: the covariates alone, before a fit.

`GateResult`, `recording_day_index`, `model_curve_bases`, `collinearity_gate`, `missing_counts`, `scale_reference`, `check_in_visit_timing`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate.py`

The visit rate series: event starts during the well visits, one model for each question.

`curve_applies`, `well_columns`, `well_terms`, `NotBuiltError`, `SeriesModel`, `on_b4`, `timing_atoms`, `terms_of`, `model_terms`, `model_reads`, `build_visit_rate_design`, `probe`, `reward_effect_rows`, `history_curve_rows`, `slope_readings`, `count_effect_rows`, `axis_counts`, `SeriesFamily`, `CohortRows`, `cohort_rows`, `not_at_risk_starts`, `model_rows`, `unit_rows`, `PreparedCohort`, `prepare_cohort`, `VisitRateFit`, `fit_visit_rate`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate_scenarios.py`

Planted scenarios of the visit rate series' step B2, as pure functions of the rows.

`interpolated_curve`, `PlantedClocks`, `Planted`, `arrival_cell_edges`, `Projection`, `poisson_projection`, `no_effect`, `constant_ratio`, `fading_ratio`, `session_log_ratios`, `differing_ratio`, `RateTable`, `rate_table_from_bins`, `rate_table_truth`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate_simulation.py`

The visit rate series' scenario list for the simulation engine: step B2.

`Config`, `synthetic_visit_rows`, `synthetic_cohort_rows`, `spread_sessions`, `real_cohort`, `smoothed_log_rate`, `shaped_clocks`, `model_name`, `simulation`, `table`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate_statistics.py`

The visit rate series' curves and values, per unit of the fit and over units.

`axis_count_table`, `model_estimands`, `unit_estimands`, `clock_curves`, `drift_curves`, `value_curves`, `lag_curves`, `history_curves`, `reward_effect_curves`, `count_effect_curves`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_tables.py`

The visit rate and content series' input tables under the data root, read once per process (no database).

`register_analyzed_keys`, `analyzed_without_rows`, `epoch_id`, `read_session_table`, `Tables`, `cached_experiences`, `load_tables`, `read_event_arms`, `ContentTables`, `session_not_at_risk`, `load_content_tables`

### `src/continuum_swr_replay/analysis/replay_models/series_comparison.py`

The held-out comparison of a series' models: one harness for every family.

`own_terms`, `with_needing`, `left_out`, `drop_one`, `adjusted_pair`, `group_models`, `Comparison`, `series_comparisons`, `variant_comparisons`, `group_comparison`, `check_penalties`, `HeldoutSettings`, `visit_folds`, `session_folds`, `Scored`, `GainColumns`, `terms_left_out`, `HeldoutFamily`, `fold_fit`, `fold_rows`, `heldout_scores`, `heldout_fold_scores`, `refuse_models_never_fitted`, `refused_fold_fits`, `heldout_gains`, `gain_summary`, `day_spread`, `only_heldout_dir`

### `src/continuum_swr_replay/analysis/replay_models/series_form.py`

The form both behavior model series share: the rate series (``rate.visit_rate``) and the content series (``content.content_series``).

`VisitRateSettings`, `TermDefinition`, `clock_smooth`, `count_smooth`, `value_smooth`, `lag_functional`, `drift_smooth`, `value_cells`, `with_given_penalties`, `BaseSeriesModel`, `joint_terms`, `series_models`, `variant`, `term_curve_names`, `curve_terms`, `state_index`, `clock_cells`, `observed_cells`, `even_cells`, `clock_grid`, `drift_grid`, `drift_cells`, `cell_index`, `grid_cells`, `quantile_cells`, `category_cells`, `outcome_columns`, `no_value`, `no_value_reason`, `fit_not_kept`, `term_left_out`, `coefficient_left_out`, `unit_columns`, `pooled_units`, `unit_keys`, `model_settings`, `resolve_animal_fit`

### `src/continuum_swr_replay/analysis/replay_models/series_readings.py`

The readings both behavior model series share: each unit's curve with its bands, and every reading over the units.

`FitOfASeries`, `event_averaged_value`, `fit_records`, `event_time_estimands`, `estimand_row`, `curve_name`, `probe_frame`, `term_rows`, `curve_rows`, `level_plus_curve_rows`, `value_curve_rows`, `lag_curve_rows`, `settings_id`, `reasons`, `summarize_estimands`, `unit_curve_rows`, `point_column`, `curve_over_animals`, `spread_over_days`, `as_ratio`, `cells_over_animals`, `interval_columns`, `animals_without`, `curve_peak`, `nearest_points`, `curve_contrast_units`, `summarize_curve_contrasts`, `units_table`, `summaries`

### `src/continuum_swr_replay/analysis/replay_models/visit_covariates.py`

The visit covariates of the rate and content series: one row per analyzed well visit.

`evidence_count`, `visits_since_patch_entry`, `visit_covariates`, `attach_visit_covariates`

### `src/continuum_swr_replay/analysis/replay_models/visit_design.py`

The well-visit time-bin design of the event-rate models.

`interval_coverage_by_bin`, `visit_timebins`, `past_events_in_visit`

### `src/continuum_swr_replay/analysis/replay_models/visit_influence.py`

The visit-influence check of a behavior model's fit, shared by the families.

`not_checked`, `visit_influence`

### `src/continuum_swr_replay/decoding/encoding_model.py`

A saved decode's fitted clusterless encoding model, read back for reuse.

`load_clusterless_encoding_model`, `clusterless_encoding_model`, `check_marks_match_encoding`, `interior_bin_distances_cm`

### `src/continuum_swr_replay/decoding/fit.py`

The decode fit: a runner's record, its detector, the fit and the files it writes.

`DecodeRunner`, `algorithm_params`, `create_detector`, `linear_environment`, `perform_decoding`

### `src/continuum_swr_replay/tables/columns.py`

The required-column check, for the code that reads the canonical tables.

_No module-level public symbols._
