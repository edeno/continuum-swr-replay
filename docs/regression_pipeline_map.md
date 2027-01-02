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

### `src/continuum_swr_replay/analysis/decode_quality/nonlocal_probability.py`

How the immobile time inside the well visits is spread over non-local probability.

`probability_counts`, `animal_probability_distribution`, `probability_share_statistics`

### `src/continuum_swr_replay/analysis/decode_quality/posterior_analysis.py`

Analysis of decoded posterior distributions.

`get_conditional_non_local_posterior`, `load_conditional_posterior`, `get_map_step_distance`, `step_distance_from_nodes`, `map_estimate_to_map_nodes`, `track_distance_cm`, `get_map_speed`, `get_posterior_stats`

### `src/continuum_swr_replay/analysis/decode_quality/quality_metrics.py`

Quality metrics for hippocampal decoding analysis.

`compute_local_decoding_error`, `local_decoding_error_statistics`, `compute_state_fraction_during_movement`, `compute_calibration_curve`, `animal_distance_by_local_probability`, `session_state_fractions`, `animal_state_fractions`, `state_fraction_statistics`, `session_decoder_quality`

### `src/continuum_swr_replay/analysis/detection/artifacts/analysis_only_run.py`

The run of analysis-only intervals: the visit, tracking and noise rules on every analyzed epoch.

`clip_to_span`, `camera_gap_rows`, `visit_rule_intervals`, `noise_window_edges`, `noise_rows`, `epoch_table`, `DayNoise`, `day_noise_intervals`, `epoch_tracking_and_visits`, `run_day`, `run_header`, `day_jobs`, `build_run`, `failed_epochs`

### `src/continuum_swr_replay/analysis/detection/artifacts/detect.py`

The artifact detector: its constants and its four rules.

`detector_constants`, `s_cores`, `t_ref_events`, `t_ca1_threshold`, `t_ca1_events`, `t_spk_events`, `t_cores`, `spike_ood`, `detect_artifacts`

### `src/continuum_swr_replay/analysis/detection/artifacts/features.py`

The artifact detector's features: S window spectra, J5 and L20 steps, spike lines, and the analysis-only noise rule N2's input (same-size marks counted per window; ``event_definition/noise_rules.py``).

`robust_scale`, `window_valid`, `window_centers`, `window_band_power`, `channel_specificity`, `level_jump`, `level_shift`, `robust_jump`, `reference_jump`, `persistent_step_count`, `nearest_mark_distance`, `spike_lines`, `same_size_marks`, `window_counts`

### `src/continuum_swr_replay/analysis/detection/artifacts/lfp_inputs.py`

The reference electrodes' LFP the artifact detector reads.

`reference_lfp`

### `src/continuum_swr_replay/analysis/detection/carey_epoch.py`

One epoch's Carey detection, on the SWR source run's inputs.

`detect_carey_epoch`

### `src/continuum_swr_replay/analysis/detection/decode_frame.py`

An epoch's decode frame, as a decode makes it.

`organize_results`, `load_epoch_data`

### `src/continuum_swr_replay/analysis/detection/detection_inputs.py`

What the replay detection runners read from a saved HPC decode and from each other.

`position_span_samples`, `marks_cache_dir`, `input_paths`, `marks_cache_path`, `load_marks`, `marks_sha256`, `decode_marks`, `carey_output_paths`, `memoryless_output_paths`

### `src/continuum_swr_replay/analysis/detection/frame_remake.py`

The frame remake: an epoch's decode frame made again from its stored decode, and the check of a remake against the stored frames.

`remake_epoch_frame`, `remake_frames`, `compare_frames`, `check_epoch_frame`, `read_raw_frame_for_check`, `check_frames`

### `src/continuum_swr_replay/analysis/detection/nonlocal_events.py`

The paper's non-local event detector applied to a decode, on one time-indexed frame.

`theta_power_zscore`, `validate_required_session_data_keys`, `validate_results_position_time_alignment`, `validate_dot_event_contract`, `get_data_over_time`, `get_event_types`

### `src/continuum_swr_replay/analysis/detection/observed_stretches.py`

Where a detector could detect, as the detection runners write it.

`stretch_table`

### `src/continuum_swr_replay/analysis/detection/ripple_tetrodes.py`

Rule R-T: per epoch, keep the CA1 band tetrodes that ripple with the rest.

`TetrodeSelection`, `TetrodeSelectionError`, `check_one_channel_per_tetrode`, `select_ripple_tetrodes`

### `src/continuum_swr_replay/analysis/detection/simulated_run.py`

The simulated run of Figure 1, decoded by the switching state-space model.

`splice_remote_stationary`, `make_example_detector`, `estimate_state_space_model`, `SimulatedRun`, `DecodedSimulation`, `spike_span`, `spike_free_span`, `simulate_run`, `StateSpaceDecode`, `read_state_space_decode`, `simulate_and_decode`

### `src/continuum_swr_replay/analysis/detection/swr_epoch.py`

One epoch's SWR detection: the four detectors on shared inputs.

`observation_table`, `measured_rate`, `choose_zugaro_channel`, `detection_channels`, `filter_detected_events`, `detect_swr_epoch`

### `src/continuum_swr_replay/analysis/event_definition/analysis_exclusions.py`

Analysis exclusions: labels, not drops, for the rules the analyses apply.

`active_reasons`, `widened`, `exclusion_labels`, `carries_active`, `ActiveExclusions`, `active_epoch_exclusions`, `require_labels_when_pinned`, `active_labeled`, `history_only`, `analysis_only_run_dir`, `epoch_exclusions`, `with_exclusion_labels`, `AnalysisOnlyRunError`, `intervals_path`, `empty_intervals`, `make_intervals`, `validate_intervals`, `write_intervals`, `read_epoch_intervals`, `stored_intervals`

### `src/continuum_swr_replay/analysis/event_definition/analysis_rules.py`

One record of the analysis rules, kept by every stored output, and the one comparison of a stored record with the rules now.

`intervals_run_settings`, `analysis_rules`, `intervals_run_rules`, `differing_rules`, `rules_staleness`, `selection_disagreement`, `intervals_run_staleness`

### `src/continuum_swr_replay/analysis/event_definition/analyzed_time.py`

The analyzed-time read point: a decode frame held to the one analyzed-time rule.

`stamp_swr_source`, `require_swr_source`, `read_swr_table`, `publish_swr_table`, `excluded_intervals`, `swr_observed_stretches`, `swr_observed_mask`, `sampled_bounds`, `swr_event_labels`, `artifact_event_drops`, `read_artifact_event_drops`, `dropped_for_excluded_time`, `dropped_on_grid`, `normalized_outside_mask`, `with_swr_source`, `excluded_intervals_of`, `excluded_intervals_by_session`, `read_dot_with_swr_source`, `read_verified_dot`, `read_verified_dot_with_swr_source`, `analyzed_bins`, `immobile_analyzed_bins`, `rest_bins`, `swr_intervals`

### `src/continuum_swr_replay/analysis/event_definition/artifact_intervals.py`

The artifact run folder: one cores file per epoch, and the run's manifest.

`ArtifactRunError`, `EpochCores`, `cores_path`, `empty_cores`, `make_cores`, `validate_cores`, `write_cores`, `read_manifest`, `read_epoch_cores`, `epoch_artifact_intervals`

### `src/continuum_swr_replay/analysis/event_definition/artifact_masks.py`

The artifact mask: the detector's cores, padded from one table.

`core_class`, `artifact_intervals`

### `src/continuum_swr_replay/analysis/event_definition/classified_table.py`

Canonical per-non-local-event classification table.

`match_swr`, `build_classified_nonlocal_event_table`

### `src/continuum_swr_replay/analysis/event_definition/cohort_selection.py`

Which events and stops an analysis is about.

`events_in_stops`, `time_mask_staleness`, `stamp_table_rules`, `table_staleness`, `output_staleness`, `select_visit_context_uncapped`, `select_analyzed_events`, `count_visit_context`, `select_events_in`, `check_visit_context_starts`

### `src/continuum_swr_replay/analysis/event_definition/decode_masks.py`

The HPC decode's masks, from the paper's SWR source.

`require_hpc_decode_sources`, `require_saved_decode_masks`, `hpc_artifact_intervals`, `hpc_ripple_power_inputs`, `HpcDecodeMasks`, `hpc_decode_masks`

### `src/continuum_swr_replay/analysis/event_definition/eligibility.py`

One analyzed-time rule for every event cohort, exposure, bin and window.

`DropReason`, `excluded_time`, `artifact_drop_reasons`, `overlaps_dropped_events`, `event_drop_reasons`, `label_drop_reasons`, `drop_labels`

### `src/continuum_swr_replay/analysis/event_definition/epoch_normalizers.py`

An epoch's run-speed baseline, shared by the decoder and the read path.

`run_speed_baseline`

### `src/continuum_swr_replay/analysis/event_definition/immobility.py`

Canonical whole-event immobility rules for neural event cohorts.

`EventDefinitionError`, `is_still`, `is_running`, `require_time_index`, `require_canonical_speed_threshold`, `event_speeds_are_immobile`, `whole_event_immobility_mask`, `filter_event_labels_by_speed`, `validate_whole_event_immobility_contract`, `validate_nonlocal_event_probability_contract`, `filter_event_intervals_by_speed`, `intervals_from_labels`, `build_speed_eligible_event_cohort`

### `src/continuum_swr_replay/analysis/event_definition/no_spike_periods.py`

No-Spike periods: when the decoder holds the No-Spike state.

`no_spike_periods`, `level_outside_periods`

### `src/continuum_swr_replay/analysis/event_definition/noise_rules.py`

An analysis-only noise rule: same-size marks on many tetrodes (N2).

`noise_rule_constants`, `n2_tetrodes_needed`, `same_size_mark_blocks`

### `src/continuum_swr_replay/analysis/event_definition/nonlocal_event_rule.py`

The non-local event rule and the SWR-overlap classification of those events.

`nonlocal_probability`, `nonlocal_state_probability`, `validate_nonlocal_event_minimum_contract`, `get_confident_times`, `detect_nonlocal_events`, `event_strict_overlap_keys`, `event_strict_overlap_mask`, `get_overlap_times`, `classify_swr_overlap`, `classify_swr_overlap_geometry`

### `src/continuum_swr_replay/analysis/event_definition/swr_source.py`

The paper's one SWR source: the direct ripple_detection 2.0 Kay inventory.

`SwrSourceError`, `swr_inventory_dir`, `artifact_intervals_dir`, `swr_source_name`, `require_one_swr_source`, `swr_epoch_id`, `swr_inventory_paths`, `inventory_manifest`, `swr_epoch_id_of_session`, `event_epoch_ids`, `event_table_epochs`, `swr_source_files`, `swr_inventory_record`, `ripple_power_inputs`, `read_observed`, `artifact_intervals`, `EpochSource`, `epoch_source`, `read_swr_inventory`, `classify`, `swr_events`

### `src/continuum_swr_replay/analysis/event_definition/visit_rule_inputs.py`

What the visit rules read on a recorded epoch: its visits and poke bouts, the decode frame's head position, and the camera's lost stretches.

`present_visits`, `setting_visits`, `EpochPosition`, `read_epoch_position`, `tracking_frames`, `read_lost_stretches`

### `src/continuum_swr_replay/analysis/event_definition/visit_rules.py`

The well-visit and tracking rules: three measurement errors and the task's edges.

`visit_end_rule_constants`, `visits_from_bouts`, `into_port_angles`, `bout_geometry`, `port_points`, `turned_around_bouts`, `classify_poke_bouts`, `visit_ends`, `track_distance_from_wells`, `excursion_intervals`, `dlc_lost_frames`, `lost_stretches`, `camera_gaps`, `head_distance_at_pokes`, `tracking_intervals`, `outside_task_intervals`

### `src/continuum_swr_replay/analysis/event_definition/well_visits.py`

Which times lie inside a well visit.

`well_visit_index`, `in_well_visit`, `in_analyzed_visit_time`, `window_in_analyzed_visit_time`, `analyzed_visit_index`, `within_visit_time_cap`, `check_visit_time_cap`

### `src/continuum_swr_replay/analysis/event_evidence/bin_facts.py`

Per-bin facts of a decode: the spikes of each bin, whether it is inside a well visit, and whether SWR detection was observed there.

`require_swr_observed`, `decoder_bin_spike_counts`, `bin_facts`

### `src/continuum_swr_replay/analysis/event_evidence/epoch_folds.py`

The cross-validation folds of an epoch's decode: whole trials balanced by destination well, each fold's encoding training bins outside it and its margin, and the check that no fold's encoding trains on its own bins.

`fold_blocks`, `fold_settings`, `epoch_folds`, `margin_in_bins`, `fold_training_masks`, `check_no_fold_leakage`, `animal_place_bins`, `place_sampling`

### `src/continuum_swr_replay/analysis/event_evidence/heldout_events.py`

Non-local events chosen from held-out data: the canonical event rule applied to the fold fit's held-out state probabilities.

`labeled_frame`, `label_bins`, `event_rows`, `shared_bin_events`, `found_again_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/heldout_events_epoch.py`

One epoch's held-out non-local events: the tables, the checks and the record.

`read_raw_frame`, `run_epoch`

### `src/continuum_swr_replay/analysis/event_evidence/heldout_runs.py`

The checks of the stored held-out runs, and the readers of the held-out tetrode run and the held-out event run.

`require_trial_folds`, `require_tetrode_holdout_folds`, `read_tetrode_holdout`, `require_fold_fit`, `HeldoutRestriction`, `restriction_inputs_note`, `restriction_input_staleness`, `heldout_restriction_refusal`, `read_heldout_restriction`, `read_figure_restriction`

### `src/continuum_swr_replay/analysis/event_evidence/likelihood_advantage.py`

Spike likelihood at decoded and actual positions, over each whole non-local event.

`advantage_from_bins`, `per_bin_advantage`, `event_scores`, `likelihood_advantage_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/nonlocal_restriction.py`

Is the non-local activity of rest the activity of sharp-wave ripples? Three decoders that differ only in when the non-local states may be occupied, scored by how well each predicts each bin's spikes.

`bin_categories`, `allowed_states`, `restricted_discrete_transitions`, `continuous_block_deviation`, `filter_identity_deviation`, `smoothed_summary`, `predictive_log_scores`, `model_scores`, `check_failures`, `em_settings`, `fresh_detector`, `em_record`, `fit_fold_detector`, `fold_detector_from_record`, `stored_fold_fit`, `stored_score_differences`, `fold_log_likelihood`, `check_place_grid`, `fold_fit_scores`, `fold_check_failures`

### `src/continuum_swr_replay/analysis/event_evidence/nonlocal_restriction_epoch.py`

One epoch of the non-local restriction run: the scores, the sums and the record.

`current_epoch_inputs`, `stored_record`, `run_epoch`

### `src/continuum_swr_replay/analysis/event_evidence/participation.py`

Tetrode participation and spike rate of non-local events, against Local rest.

`local_rest_mask`, `control_starts`, `control_windows`, `windows_in_local_rest_anywhere`, `window_stops`, `tetrode_spike_counts`, `participation_and_rate`, `participation_statistics`, `participation_differences`, `participation_staleness`

### `src/continuum_swr_replay/analysis/event_evidence/per_event_run.py`

What the per-event runners share: their arguments, the canonical event table, their input records, an epoch's decode inputs, the CPU and GPU worker pools, and the epoch loop that writes each epoch's record and gathers the run's manifest (``runs.epoch_records``).

`configure_logging`, `event_table_path`, `file_input`, `trials_input`, `run_input`, `restriction_bin_columns`, `participation_input`, `decode_time`, `add_run_arguments`, `select_epochs`, `gather`, `add_cpu_arguments`, `cpu_pool`, `add_restriction_dir_argument`, `restriction_run_dir`, `add_bin_facts_dir_argument`, `bin_facts_run_dir`, `use_gpu`, `add_gpu_arguments`, `gpu_pool`, `EpochInputs`, `epoch_inputs`, `run`

### `src/continuum_swr_replay/analysis/event_evidence/restriction_contrasts.py`

The restriction decoders' models and contrasts, and the sums of a restriction run's per-bin scores.

`score_columns`, `table_models`, `table_score_columns`, `table_contrasts`, `restriction_sums`, `share_outside_swr`, `ratio_or_nan`

### `src/continuum_swr_replay/analysis/event_evidence/restriction_totals.py`

The non-local restriction contrasts over all immobile time, and outside SWRs.

`swr_margin_bands`, `place_sampling_bands`, `restriction_time_sums`, `epoch_outside_swr_gains`, `epoch_immobile_gains`, `epoch_inside_swr_gains`, `epoch_contrast_gains`, `contrast_gain_statistics`, `outside_swr_not_observed_counts`, `epoch_outside_swr_subset_gains`, `outside_swr_subset_statistics`, `outside_swr_subset_shares`, `outside_swr_gain_statistics`, `outside_swr_statistics`, `inside_swr_gain_statistics`, `immobile_gain_statistics`, `RestrictionFigureStatistics`, `restriction_figure_statistics`, `SwrAllowedStatistics`, `swr_allowed_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/restriction_windows.py`

The non-local restriction models summed over event windows.

`bin_fact_columns`, `outside_swr_bins`, `not_observed_outside_swr_bins`, `restriction_window_sums`, `window_bin_fact_sums`, `window_table`, `window_bounds`, `check_facts_time`, `outside_swr_window_counts`, `window_spike_counts`, `contrast_column`, `window_contrasts`, `restriction_window_statistics`, `run_epoch`

### `src/continuum_swr_replay/analysis/event_evidence/shared_content.py`

Shared content: during an event, do the tetrodes point to the same remote place?

`width_bins`, `width_matched`, `agreement_by_width_statistics`, `SharedContentStatistics`, `shared_content_statistics`

### `src/continuum_swr_replay/analysis/event_evidence/spike_evidence.py`

Spike evidence of non-local events: does the prior-excluded spike likelihood favor the decoded location over the animal's?

`build_session_events`, `stored_likelihood_columns`, `stored_event_likelihood`, `window_spike_counts`, `event_metrics`, `with_event_ids`, `in_analyzed_subset`

### `src/continuum_swr_replay/analysis/event_evidence/spike_evidence_epoch.py`

One epoch's spike-evidence metrics: its sampled events, each scored.

`load_marks`, `events_with_map_in_left_out_bins`, `analyze_session`

### `src/continuum_swr_replay/analysis/event_evidence/tetrode_holdout.py`

Held-out tetrode score of each non-local event: does the rest of the population's position estimate predict a tetrode left out of the decoder better than local coding does?

`FoldTerms`, `fold_terms`, `state_log_likelihood`, `spatial_distribution`, `predictive_log_score`, `hpd_lengths`, `rate_terms`, `spike_information`, `reference_settings`, `null_donors`, `null_pairs`, `window_rows`, `window_sums`, `heldout_terms`, `holdout_scores`, `require_run_columns`, `window_scores`, `holdout_statistics`

### `src/continuum_swr_replay/analysis/event_properties/brain_state_reference.py`

Theta, ripple and MUA levels of running and of quiet rest, the references for an event's.

`regime_masks`, `matched_window_means`, `brain_state_reference`

### `src/continuum_swr_replay/analysis/event_properties/class_or_continuum.py`

One class or two: do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power?

`sarle_bimodality`, `dip_test`, `kde_modes`, `matched_unimodal_sample`, `matched_lognormal_sample`, `two_class_mixture_sample`, `common_support`, `StepFit`, `fit_step`, `overall_step_share`, `simulate_step_data`, `sustained_level`, `kay_like_intervals`, `kay_criterion`, `simulate_ripple_events`, `event_ripple_power`, `robust_sd`, `distribution_table`, `property_frame`, `design_rows`, `step_table`, `distribution_simulation`, `step_simulation`, `spot_check_events`, `label_agreement`

### `src/continuum_swr_replay/analysis/event_properties/content_along_arms.py`

Where along the track event content sits: each time bin's arm and place on it.

`sequence_bins_by_epoch`, `event_place_mass`, `check_arm_orientation`, `arm_positions`, `distance_to_nearest_well`, `arm_lengths_cm`, `mean_arm_length_cm`, `even_content`, `content_density_along_arms`, `leaf_and_trunk_profiles`, `log2_density_against_even`, `distance_from_animal_shares`, `content_place_shares`, `epoch_place_shares`, `place_share_intervals`, `place_share_statistics`, `event_place_shares`, `event_well_counts`, `well_count_shares`, `event_patch_counts`, `patch_count_shares`, `patch_content_shares`, `event_start_end`, `start_end_shares`, `remote_well_share_by_extent`, `zone_density_statistics`

### `src/continuum_swr_replay/analysis/event_properties/content_place_rate.py`

How much the tetrodes fire, in the encoding model, at an event's decoded place.

`real_places`, `place_ranks`, `nearest_places`, `epoch_place_rates`, `low_rate_events`, `low_rate_share_statistics`, `rank_tenth_shares`

### `src/continuum_swr_replay/analysis/event_properties/content_runs.py`

The readers of the content runs: the content-mass run (``scripts/event_properties/measure_content_mass_along_arms.py``) and the content-along-arms run (``scripts/event_properties/measure_content_along_arms.py``), read over the events of a table and summed into the tables that the statistics of ``content_along_arms`` take.

`content_mass_along_arms`, `content_mass_tables`, `with_event_start_end`, `content_along_arms_bins`

### `src/continuum_swr_replay/analysis/event_properties/epoch_measurements.py`

The readers of the per-epoch measurements checked against the decodes: the brain-state reference, the counts by signal, and the windows around event starts and No-Spike starts (``scripts/event_properties/measure_trigger_windows.py``, ``measure_gamma_trigger_windows.py``).

`checked_reference`, `read_checked`, `read_trigger_windows`, `read_gamma_trigger_windows`

### `src/continuum_swr_replay/analysis/event_properties/event_analysis.py`

Analysis functions for manipulating and characterizing detected events.

`get_event_start_end_times`

### `src/continuum_swr_replay/analysis/event_properties/event_speed.py`

How fast a non-local event's content moves along the track: two measures.

`nonnegative_line`, `map_line_fit_speed`, `transport_edges`, `transport_distance`, `transport_slope_speed`, `event_speeds`, `with_event_speed`

### `src/continuum_swr_replay/analysis/event_properties/event_statistics.py`

Summary statistics of the immobile non-local events.

`compute_swr_overlap_class_counts`, `overlap_class_animal_shares`, `overlap_class_statistics`, `state_composition_statistics`, `boundary_offsets`, `boundary_offset_distribution`, `boundary_offset_statistics`, `one_swr_offset_statistics`, `boundary_timing_classes`, `boundary_timing_statistics`, `boundary_both_ends_differ_statistics`, `reference_medians`, `matched_reference_medians`, `event_signal_statistics`, `power_change_statistics`, `rest_matched_theta_statistics`, `spike_evidence_statistics`, `peak_ripple_mode_statistics`, `animal_signal_shares`, `nonlocal_below_threshold_statistics`, `nonlocal_share_above_statistics`, `main_step_fits`, `threshold_step_statistics`, `most_steps`, `class_medians`, `animal_class_medians`, `property_distribution`, `hpd_distribution`, `hpd_tight_share_statistics`, `content_distance_distribution`, `content_distance_band_statistics`, `n_animals_in_direction`, `quadrant_fractions`

### `src/continuum_swr_replay/analysis/event_properties/gamma_power.py`

Slow- and fast-gamma power of CA1 on the decode grid: z-scored per epoch, and its change against quiet rest in dB (``power_change_db``).

`band_power`, `stretch_band_power`, `recorded_mask`, `zscore_on`, `event_means`, `samples_in_intervals`, `power_change_db`, `matched_level`, `epoch_gamma`

### `src/continuum_swr_replay/analysis/event_properties/gamma_trigger_windows.py`

One epoch's slow- and fast-gamma windows around event starts (Figure 3's supplement, S3 i and j).

`measure`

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

`detect_classified_events`, `epoch_sweep_counts`, `rule_rows`, `check_rule_counts`, `sweep_statistics`, `criterion_agreement`

### `src/continuum_swr_replay/analysis/event_properties/start_and_rest_theta.py`

Each non-local event's start distance, and the theta of duration-matched quiet rest.

`start_and_rest_theta`

### `src/continuum_swr_replay/analysis/event_properties/state_by_signal.py`

Ripple power and MUA of confident Local time against confident non-local time.

`state_classes`, `state_signal_counts`, `state_distribution`, `detection_level_statistics`

### `src/continuum_swr_replay/analysis/event_properties/triggered_analysis.py`

Event-triggered analysis: signal windows around events, and their averages.

`get_signal_windows`, `triggered_windows`, `epoch_labels`, `animal_quartiles`, `animal_balanced_quartiles`, `lag_column`, `frame_event_counts`, `event_start_windows`, `epoch_trigger_windows`, `stored_windows_of`, `stored_triggered_curves`, `stored_animal_window_medians`, `stored_no_spike_trace`

### `src/continuum_swr_replay/analysis/event_tables/_common.py`

Shared parts of the per-grain table builders.

`prepare_dot`, `complete_event_mask`, `align_posterior_to_dot`, `safe_mode`, `first_row_floats`, `strict_sum`, `align_count_matrix`, `assert_event_label_alignment`, `assert_single_session_alignment`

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

`build_session_tables`, `assemble_canonical_tables`, `standardize_event_arm`

### `src/continuum_swr_replay/analysis/event_tables/retrospective_metrics.py`

Per-event retrospective metrics: does an event's replay content align with the arm the animal visited next (or just left)?

`arm_path_well_to_well`, `chosen_arm_fraction`, `chosen_arm_fraction_prev`, `ends_at_next`, `ends_at_prev`, `contains_path_to_next`, `contains_path_from_prev`, `chosen_patch_fraction`, `ends_at_next_patch`, `compute_retrospective_metrics`

### `src/continuum_swr_replay/analysis/event_tables/stop_table.py`

Canonical stop-grain builder: one row per stopping period.

`build_stop_table`, `add_nonlocal_swr_split`

### `src/continuum_swr_replay/analysis/event_tables/table_contracts.py`

Scientific table contracts beyond the generic covariate schema stamp.

`require_visit_context_labels`, `event_bin_total_column`, `validate_event_arm_table`, `validate_event_patch_table`

### `src/continuum_swr_replay/tables/event_ids.py`

Stable row identities: the ``event_id`` and ``stop_id`` hashes.

`hash_event_id`, `validate_event_ids`, `hash_stop_id`

### `src/continuum_swr_replay/tables/session_keys.py`

The natural key for one recording session: (animal, session_date, epoch).

`unit_key`, `fit_by_columns`, `unit_fields`, `session_key_set`, `n_sessions`, `subset_max_per_animal`, `one_session`, `present_session_columns`, `require_session_unique_ids`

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

`behavioral_location_from_port_experiences`, `summarize_behavioral_location`, `add_trial_context`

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

`canonical_port_value_history`, `canonical_trial_switch_history`, `add_uncertainty_covariates`

### `src/continuum_swr_replay/analysis/behavior/covariates/history/visit_recency.py`

Visit-recency covariates: how recently (and whether ever) each arm was visited, at event time.

`center_visit_recency_within_event`, `spline_visit_recency_within_event`, `visit_recency_all_events`, `arm_never_visited_all_events`, `visit_recency_and_never_visited_all_events`

### `src/continuum_swr_replay/analysis/behavior/covariates/interactions.py`

The interaction (product) design columns, each declared once with its factors.

`factor_source`, `interaction_product`, `attach_interactions`

### `src/continuum_swr_replay/analysis/behavior/covariates/spatial.py`

Graph-spatial helpers for per-arm predictors and QC metrics.

`dist_to_arm_from_well`, `arm_dist_rank`, `arm_adjacency`, `path_continuity`

### `src/continuum_swr_replay/analysis/behavior/covariates/visit_intervals.py`

An epoch's well-visit intervals, from its cached port experiences.

`prepared_port_experiences`, `well_visit_times`, `AnalyzedVisits`, `analyzed_visits`

### `src/continuum_swr_replay/analysis/behavior/spatial_mapping.py`

Map decoded replay positions to spatial units (arms).

`map_estimate_to_arm`, `arm_to_well`, `well_to_arm_set`, `single_arm_from_well`, `arms_of_wells`, `arm_to_patch`, `build_well_to_arm_map`, `stay_indicator_from_patches`, `stay_indicator`

### `src/continuum_swr_replay/analysis/event_tables/uncertainty.py`

Per-event decoder-confidence summaries from the arm-marginal posterior.

`posterior_peak_mean`, `posterior_entropy_mean`, `posterior_hpd_width`, `posterior_hpd_widths`

### `src/continuum_swr_replay/analysis/replay_models/covariate_timing.py`

Per-covariate pre/post-outcome timing registry + model-build enforcement.

`timing_of`, `assert_predictor_timing`

### `src/continuum_swr_replay/tables/covariate_registry.py`

Covariate naming contract -- the runtime half of the 2026-08-21 rename.

`row_keys`, `Entry`, `canonical_names`, `RegistryError`, `validate`, `assert_canonical_vocabulary`, `assert_unique_scientific_rows`, `stamp_covariate_schema`, `require_covariate_schema`

### `src/continuum_swr_replay/tables/standardization.py`

Pooled-global standardization of continuous covariates (`<col>_z`).

`attach_standardized`, `assert_standardized_present`, `assert_standardized_matches_reference`, `save_reference`, `load_reference`

## Specs

The design constants the models share with the covariate builders.

### `src/continuum_swr_replay/analysis/behavior/design_constants.py`

Design constants shared by the covariate builders and the models.

_No module-level public symbols._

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

### `src/continuum_swr_replay/analysis/regression/design.py`

The design a list of model terms (:mod:`.terms`) builds on the pooled rows, the same for every session.

`copy_name`, `Standardization`, `standardization`, `DesignTerm`, `DesignCache`, `smooth_basis`, `SessionDesign`, `LinearPredictor`, `Design`, `UnitFitRefused`, `ColumnsTooSmall`, `build_design`

### `src/continuum_swr_replay/analysis/regression/folds.py`

Folds of whole trials, balanced by destination well, long stays cut into pieces.

`trial_segments`, `trial_bin_share`, `task_segment_starts`, `capped_groups`, `trial_folds`, `trial_folds_and_groups`

### `src/continuum_swr_replay/analysis/regression/influence.py`

How much each group of a fit's rows moves the fit: leave-one-group-out influence and leverage from one Newton step at the stored fit, with no refit.

`GroupInfluence`, `FitPenalty`, `group_influence`, `fit_penalty`, `term_shifts`

### `src/continuum_swr_replay/analysis/regression/interleaved.py`

The interleaved search of mgcv's ``bam`` (``bgam.fitd`` with ``Sl.fitChol``), pooled over many responses on one design.

`InterleavedControl`, `InterleavedSearch`, `saturated`, `coefficient_step_and_row_pass`, `working_each`, `steps_each`, `relative_change`, `stopped`, `to_halve`, `interleaved_search`

### `src/continuum_swr_replay/analysis/regression/likelihoods.py`

Log-likelihoods of the shared fitter and their derivatives on the eta scale.

`Likelihood`, `weighted_gram`, `upper_pairs`, `mirrored`, `Poisson`, `Bernoulli`, `Gaussian`, `softmax_by_group`, `GroupedSoftmax`, `mean`, `draw`

### `src/continuum_swr_replay/analysis/regression/newton.py`

Penalized Newton fit at fixed penalty strengths, in float64.

`NewtonFit`, `check_design_finite`, `running_away_columns`, `column_reach`, `running_away_from_reach`, `factor_is_finite`, `rounding_slack`, `Problem`, `Iteration`, `penalized_newton`, `fit_one`, `fit_batch`

### `src/continuum_swr_replay/analysis/regression/padding.py`

Rows padded to a few bucket sizes, so that a jitted kernel compiles once per bucket rather than once per session.

`bucket_size`, `group_starts`, `group_sizes`, `pad_values`, `Rows`, `Groups`, `pad_rows`, `pad_groups`

### `src/continuum_swr_replay/analysis/regression/penalty_search.py`

The penalty strengths shared by the sessions: the search over the log penalties by pooled REML, whose score and derivatives are :mod:`.reml`'s.

`PenaltySearchNotConverged`, `SetAsideSession`, `PenaltySearch`, `PooledFit`, `HeldEvaluator`, `grid_start`, `search_log_penalties`, `at_boundary`, `RefitEnd`, `SessionRefit`, `refit_session`, `by_status`, `held_blocks`, `refine_penalties`, `select_penalties`, `fit_at_penalties`

### `src/continuum_swr_replay/analysis/regression/per_response.py`

Each response's own log penalties, chosen by its own REML, on one shared design (:func:`.response_search.select_response_penalties` with ``choice="per_response"``).

`PerResponseInterleaved`, `PerResponseFit`, `select_per_response`, `fit_each_response`

### `src/continuum_swr_replay/analysis/regression/pspline.py`

Cubic P-splines: a B-spline basis on fixed, equally spaced knots.

`ConstrainedSmooth`, `PSplineBasis`, `difference_penalty`, `sum_to_zero_constraint`, `point_constraint`, `penalty_rank`

### `src/continuum_swr_replay/analysis/regression/record.py`

The fit-row record: one row per (model, kind, unit of the fit) of every fit.

`NoFit`, `PenaltySet`, `PenaltyEntry`, `reml_outcomes`, `FitRecord`

### `src/continuum_swr_replay/analysis/regression/reml.py`

The REML score of a fit at given penalty strengths, with exact derivatives.

`FreeDirection`, `PenaltyBlock`, `SessionData`, `RemlScore`, `PooledScore`, `in_null_space`, `check_blocks`, `assemble_penalty`, `penalty_stack`, `summed`, `free_basis`, `log_pseudo_determinant`, `rotate_by_eigenvectors`, `rotate_both`, `null_dimension`, `coefficient_derivatives`, `block_masks`, `laplace_summary`, `reml_and_derivatives`, `ranks`, `session_label`, `check_active`, `positions`, `labeled_score`, `pooled_failure`, `session_failure`, `pooled_reml`, `pooled_reml_at_indices`, `named_coordinates`

### `src/continuum_swr_replay/analysis/regression/response_search.py`

The entry of the many-responses fitter: one log penalty per block, by REML pooled over the responses, or each response its own, by the nested or the interleaved search.

`select_response_penalties`

### `src/continuum_swr_replay/analysis/regression/response_start.py`

The options and the start of the many-responses penalty search: the names of :func:`.response_search.select_response_penalties`' starts, searches and choices, the start values (mgcv's ``initial.sp`` per response: :func:`weighted_diagonals`, :func:`initial_penalties`), the responses of the grid (:func:`grid_responses`), the screen of every response at one point (:func:`screen`, :func:`continued`, :func:`sorted_by_fit`) and the pooled choice's result (:func:`pooled_result`).

`weighted_diagonals`, `initial_penalties`, `initial_from_diagonal`, `grid_responses`, `screen`, `continued`, `sorted_by_fit`, `pooled_result`

### `src/continuum_swr_replay/analysis/regression/responses.py`

Many responses on one shared design, each with its own coefficients, and a pooled REML choice of the penalties over them, in float64.

`KeptChunks`, `device_limit`, `ResponseFits`, `PooledResponseFit`, `Inactive`, `linear_predictor`, `information_and_score`, `summaries`, `derivatives`, `Responses`, `converged_parts`, `summarized`, `scored`, `response_fits`, `check_rho`, `fit_responses`, `ResponseEvaluator`

### `src/continuum_swr_replay/analysis/regression/runtime.py`

How the fitter's JAX code runs: float64 for each call, one device, float64 kernels, and a log of the programs traced.

`in_float64`, `live_programs`, `CompileLog`, `float64_kernel`

### `src/continuum_swr_replay/analysis/regression/sessions.py`

The fitting loop: one design, one fit for each unit of the fit.

`UnitNotFitted`, `NumericalFitFailure`, `DesignNotIdentified`, `UnitDesign`, `UnitFit`, `column_sums_of`, `held_from`, `fit_units`, `fit_sessions`, `UnitReplay`, `replay_unit`

### `src/continuum_swr_replay/analysis/regression/stored_design.py`

The check of a design rebuilt for a stored fit against the fit's record.

`RebuiltDesignMismatch`, `first_key_difference`, `standardization_equal`, `rebuilt_design_refusal`, `check_rebuilt_terms`, `check_rebuilt_design`

### `src/continuum_swr_replay/analysis/regression/support.py`

The support rule: whether a session's design can estimate a simple term.

`Removed`, `Support`, `level_support`, `binary_support`, `slope_support`, `zero_split_support`, `design_support`, `require_tested_penalized`

### `src/continuum_swr_replay/analysis/regression/terms.py`

The model terms: the specifications a model is written with, the same for every session.

`log_penalty_from_prior_sd`, `Category`, `Smooth`, `LinearFunctional`, `SmoothSum`, `Slope`, `Offset`, `columns_read`, `term_reads`, `coded_levels`, `term_name`, `design_names`, `with_penalty`

### `src/continuum_swr_replay/analysis/regression/units.py`

The reduction of one estimate per unit of a fit, and the values of a fit's records.

`unit_values`, `unit_estimate`, `unit_summary`, `unit_series`, `without_value_column`, `summarize_units`

## Runners

Command-line entry points that fit or plot a ladder.

### `scripts/behavior/build_qvals_table.py`

Per-stop RL-model values via DataJoint — canonical, complete, timestamp-aligned.

`run_build_qvals_table`, `main`

### `scripts/decoding/measure_decoder_quality.py`

Measure each analyzed epoch's decoder quality: Local-state error, state fractions, calibration.

`measure_epoch`, `main`

### `scripts/decoding/measure_nonlocal_probability.py`

Count each epoch's immobile time bins inside the well visits by non-local probability.

`measure`, `main`

### `scripts/decoding/run_decoding_bandit.py`

Main script for running continuum neural decoding on spatial bandit task data.

`save_results_and_model`, `decode_epoch`, `parse_decode_args`, `run_decode`, `remake_main`, `main`

### `scripts/decoding/store_example_session.py`

Store the recording of one epoch that a figure draws beside its decode.

`session_tables`, `main`

### `scripts/detection/run_artifact_detection.py`

Detect LFP and spike artifacts in every epoch's CA1 data, on CPU.

`detector_constants`, `run_settings`, `run_epoch`, `summary`, `register_epochs`, `build_parser`, `main`, `run`

### `scripts/detection/run_carey_detection.py`

Run Carey's candidate detector on every epoch's CA1 LFP and multiunit spikes.

`swr_run_inputs`, `run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/replay_models/launch_series.py`

Run the stages of a model series run (rate, content or mPFC) in tmux, with many workers.

`parser`, `heldout_options`, `stage_tag`, `allocator`, `room_needed`, `n_workers`, `worker_commands`, `driver`, `main`

### `scripts/replay_models/verify_series_fits.py`

Fully check every stored fit of a finished rate, content or mPFC series run.

`main`

### `scripts/tables/assemble_replay_content_shards.py`

Assemble disjoint Replay table shards into one canonical candidate bundle.

`assemble_replay_content_shards`, `assemble_replay_stop_shards`, `main`

### `scripts/tables/prepare_replay_content_data.py`

Build the four canonical replay-content tables across all sessions.

`run_prepare_data`, `main`

### `scripts/tables/write_regeneration_manifest.py`

Validate candidate covariate bundles and write a release manifest.

`write_manifest`, `main`

## Aggregation

Across-session and across-animal summaries, contrasts and model comparison over the per-session fits.

### `src/continuum_swr_replay/analysis/event_tables/summaries.py`

Per-event replay summaries from decoder outputs.

`posterior_to_arm_marginal`, `arm_map_from_posterior`, `group_by_event`, `n_nonlocal_bins`, `nonlocal_weight_sum`, `posterior_mass_total`, `arm_count_hard`, `arm_count_soft`, `arm_posterior_mass`, `arm_fraction_from_event_total`

### `src/continuum_swr_replay/analysis/event_tables/trajectory.py`

Per-event replay-trajectory rollups, shared by both event-table builders.

`brain_state_means`, `ahead_behind_summary`, `trajectory_dynamics`, `compute_trajectory_rollups`

## Readers and QA

Artifact I/O, provenance gating, and the diagnostics that check the tables and the fits.

### `scripts/checks/american_spelling.py`

Find, or fix, British spellings in the repository's tracked text.

`americanize`, `americanize_prose`, `americanize_notebook`, `read_as`, `americanized`, `tracked_files`, `british_spellings`, `fix`, `main`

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

`fixture_path`, `run_bam`, `main`

### `scripts/checks/compare_memoryless_to_reference.py`

Run the port and the reference's own arithmetic on one input, and compare.

`overlap`, `shuffle_permutations`, `p_values`, `passes`, `compare`, `reference_row`, `compare_variants`, `decode_sweep_cell`, `sweep_totals`, `main`

### `scripts/checks/compare_mpfc_series_to_mgcv.py`

Compare the mPFC series' fits with mgcv on one synthetic recording day.

`prepared_day`, `run_mgcv`, `main`

### `scripts/checks/compare_regression_reference.py`

Fit a real slice with the shared regression fitter, and compare it with a stored fit of the same slice.

`rate_sessions`, `content_sessions`, `rate_records`, `content_records`, `real_slice`, `why_not_a_write_folder`, `main`

### `scripts/checks/compare_regression_to_mgcv.py`

Compare the shared regression fitter with mgcv on small synthetic data sets.

`run_mgcv`, `main`

### `scripts/checks/compare_regression_to_neurospatial.py`

Fit a one-term Poisson model with neurospatial's REML and write the fixture.

`make_data`, `main`

### `scripts/checks/compare_to_golden_baseline.py`

Diff a candidate replay_content root against a frozen golden baseline.

`main`

### `scripts/checks/diagnose_trial_detection.py`

Diagnostic figures for trial-detection and predictor semantics.

`figure_trial_sanity`, `figure_predictor_collapse`, `main`

### `scripts/checks/freeze_regression_baseline.py`

Freeze the current canonical tables as a read-only baseline.

`freeze`, `main`

### `scripts/checks/mutation_check.py`

Objective AST mutation check for value-critical builder logic.

`check`, `main`

### `scripts/checks/simulate_interval_coverage.py`

Coverage of the animal-balanced interval under three ways to resample.

`main`

### `scripts/checks/table_parity.py`

Regenerate the canonical tables into a scratch root and diff two roots.

`regen`, `diff`, `main`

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

### `scripts/detection/run_analysis_only_intervals.py`

Build a run of analysis-only intervals for the analyzed epochs, on CPU.

`build_parser`, `main`

### `scripts/detection/sweep_memoryless_controls.py`

What each detector does with activity that is not one clean replay.

`main`

### `scripts/detector_comparison/add_state_shares.py`

Add each compared event's Local, No-Spike, non-local and uncertain shares to an event features run.

`shares_path`, `epoch_state_shares`, `main`

### `scripts/detector_comparison/measure_exposure_in_well_visits.py`

Measure each epoch's non-local detector exposure, and its part inside the well visits.

`main`

### `scripts/detector_comparison/report_inventory_comparison.py`

Report one inventory comparison run: its counts per session and per animal.

`write_report`, `main`

### `scripts/detector_comparison/run_event_features.py`

Event features of every compared event, one epoch per task.

`run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/detector_comparison/run_inventory_comparison.py`

Compare the replay-detection inventories, one epoch at a time.

`bounds_mismatch`, `run_epoch`, `summary`, `run_settings`, `main`, `run`

### `scripts/detector_comparison/sweep_memoryless_heldout.py`

Does each detector's content reproduce in cells it never saw?

`main`

### `scripts/event_evidence/analyze_event_spike_evidence.py`

Spike-evidence reality analysis for non-SWR non-local events.

`default_cache_dir`, `default_output_dir`, `find_sessions`, `epoch_environment`, `epoch_log_path`, `batch_settings`, `epoch_arguments`, `run_epoch_process`, `score_epoch`, `run_batch`, `main`

### `scripts/event_evidence/detect_heldout_events.py`

Non-local events detected from held-out data, for Figure 2's panel j.

`main`

### `scripts/event_evidence/measure_bin_facts.py`

Each decode bin's spikes over every tetrode, whether it is inside a well visit, and whether SWR detection was observed there.

`run_epoch`, `main`

### `scripts/event_evidence/measure_event_participation.py`

Tetrode participation and spike rate of each non-local event, against Local rest.

`epoch_events`, `load_spike_times`, `epoch_table`, `run_epoch`, `main`

### `scripts/event_evidence/run_state_evidence.py`

Held-out spike evidence for each decoder state, on every canonical HPC decode.

`run_epochs`, `summarize`, `build_parser`, `resummarize`, `main`

### `scripts/event_evidence/score_event_likelihood_advantage.py`

Spike likelihood at decoded and actual positions, for every canonical non-local event.

`epoch_events`, `epoch_scores`, `run_epoch`, `main`

### `scripts/event_evidence/score_nonlocal_restriction.py`

Per-bin scores of the four non-local restriction models on every analyzed epoch.

`fit_settings`, `main`

### `scripts/event_evidence/score_tetrode_holdout.py`

Held-out tetrode score of every canonical non-local event and its Local-rest control.

`run_epoch`, `main`

### `scripts/event_evidence/split_state_evidence_by_swr.py`

Held-out spike evidence of Non-Local bouts, split by SWR coupling.

`label_epoch`, `main`

### `scripts/event_evidence/sum_nonlocal_restriction_windows.py`

The non-local restriction scores summed over the canonical events and their controls.

`check_holdout_inputs`, `event_table_note`, `main`

### `scripts/event_evidence/summarize_state_calibration_in_visits.py`

Summarize the held-out state calibration over the immobile windows inside the well visits.

`epoch_windows`, `main`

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

`main`

### `scripts/event_properties/measure_nonlocal_by_signal.py`

Count each epoch's immobile time bins by ripple power, by MUA and by non-local probability.

`measure`, `main`

### `scripts/event_properties/measure_ripple_class_structure.py`

One class or two: do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power?

`out_dir`, `measure_epoch`, `run_measure`, `load_events`, `read_spot_check_windows`, `run_analyze`, `main`

### `scripts/event_properties/measure_state_by_signal.py`

Count each epoch's immobile time bins by ripple power, by MUA and by decoder state.

`measure`, `main`

### `scripts/event_properties/measure_trigger_windows.py`

Store each epoch's signal windows around event starts and No-Spike starts.

`measure`, `main`

### `scripts/event_properties/sweep_event_rule.py`

Count the non-local events, and those with no SWR, at other settings of the event rule.

`main`

### `scripts/workflows/run_refits.py`

Rebuild the canonical tables, in dependency order.

`Run`, `select`, `missing_prerequisites`, `run_env`, `schedule`, `print_plan`, `main`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/epoch.py`

One epoch's held-out spike evidence: its per-window table and validation record.

`decode_files`, `stored_log_likelihood`, `relative_error`, `time_held_out_record`, `epoch_table`, `epoch_rows`, `require_cpu`, `decode_file_stats`, `reuse_reason`, `canonical_epochs`, `output_paths`, `run_settings`, `run_epoch`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/evidence.py`

Held-out evidence of every window, by tetrode half (see the package notes).

`held_out_evidence`, `window_evidence`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/io.py`

Code versions and the decode's stamp, shared by the state-evidence runners.

`code_version`, `saved_decode_masks`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/report.py`

The state-evidence run's report: its README text and its pooled tables on disk.

`caveats`, `write_csv`, `read_epoch_windows`, `write_summary_tables`, `readme`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/summary.py`

Summary statistics of the per-window table, over epochs nested in animals.

`probability_bin_center`, `sign_flip_p`, `stratified_bootstrap_ci`, `ols_slope_ci`, `epoch_summaries`, `epoch_summary_kind`, `epoch_slopes`, `nested_intervals`, `animal_step`, `AnimalTTest`, `animal_t_test`, `paired_bouts`, `bout_animal_summaries`, `bout_statistics`, `calibration_statistics`, `rate_calibration`, `coordinated_silence`, `summarize_state_evidence`, `split_non_local_by_swr`, `calibration_windows_in_well_visits`, `mark_bouts_in_well_visits`, `bout_visit_counts`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/terms.py`

Per-tetrode likelihood terms, and the encodings and decode files they come from.

`load_detector`, `encoding_inputs`, `load_encoding`, `encoding_comparison`, `event_likelihood`, `nearest_interior_bins`, `interior_bin_mask`, `subnormal_occupancy_bin_mask`, `TetrodeTerms`, `per_tetrode_terms`, `time_folds`, `training_spike_bins`, `running_only_masks`, `spikes_in_bins`, `load_marks_and_training_mask`, `refit_encoding`

### `src/continuum_swr_replay/analysis/event_evidence/state_evidence/windows.py`

Speed regimes and the windows scored: bouts, matched windows, calibration windows.

`keyed_rng`, `with_keys`, `regimes`, `analyzed_regimes`, `valid_starts`, `state_bouts`, `matched_windows`, `calibration_windows`, `build_windows`, `event_bins`, `epoch_windows`, `tetrode_halves`, `null_partners`, `window_folds`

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

`umask_file_mode`, `publish_canonical`, `parquet_path`, `resolved_table_path`, `write_table`, `write_atomically`, `write_parquet_atomically`, `read_table`, `read_attrs`, `table_exists`, `release_files`

### `src/continuum_swr_replay/tables/parity.py`

Keyed table-to-table parity checks shared across the pipeline.

`diff_table`, `TableParity`, `table_problems`, `compare_table_roots`

### `src/continuum_swr_replay/tables/versions.py`

Centralized schema/version literals for the covariate pipeline.

`assert_versions_compatible`

## Unassigned

Modules under a mapped root that no stage pattern claims. A module landing here means `write_pipeline_map.py` needs a stage rule, not that the module is unused.

### `scripts/replay_models/content/assess_content_series.py`

Assess the stored fits of a content series run: the held-out comparison and the goodness-of-fit checks.

`main`

### `scripts/replay_models/content/draw_content_maps.py`

Draw the content maps: where the content of the analyzed events lies on the track, for SWR and No SWR events, in a common frame of the track.

`collect`, `write_values`, `draw_set`, `main`

### `scripts/replay_models/content/fit_content_series.py`

Fit the models of the content series, and store the fits.

`main`

### `scripts/replay_models/content/read_content_series.py`

Read the stored fits of a content series run: the unit tables and the readings over units, without a new fit.

`main`

### `scripts/replay_models/mpfc/assess_mpfc_series.py`

Assess the stored fits of an mPFC series run: the held-out comparison and the goodness-of-fit checks.

`main`

### `scripts/replay_models/mpfc/fit_mpfc_series.py`

Fit the models of the mPFC series, and store the fits.

`main`

### `scripts/replay_models/mpfc/read_mpfc_series.py`

Read the stored fits of an mPFC series run: the per-cell readings and the readings over cells, days and animals, without a new fit.

`main`

### `scripts/replay_models/mpfc/run_place_simulation.py`

A limited simulated run of the mPFC series' place models on one synthetic day (the project lead's decisions of 2026-12-11).

`synthetic_day`, `one_fit_seconds`, `run`, `gains_table`, `main`

### `scripts/replay_models/rate/assess_rate_series.py`

Assess the stored fits of a rate series run: the held-out comparison and the goodness-of-fit checks.

`main`

### `scripts/replay_models/rate/check_visit_covariate_collinearity.py`

The collinearity gate of the rate series' covariates, on the analyzed visits.

`input_paths`, `output_paths`, `main`

### `scripts/replay_models/rate/draw_condition_rasters.py`

Draw the event rasters by condition of a rate series run: working views for the lab, not paper figures.

`main`

### `scripts/replay_models/rate/fit_rate_series.py`

Fit the models of the visit rate series, and store the fits.

`make_plan`, `main`

### `scripts/replay_models/rate/read_rate_series.py`

Read the stored fits of a rate series run: the unit tables and the readings over units, without a new fit.

`main`

### `src/continuum_swr_replay/analysis/event_tables/epoch_counts_run.py`

The skeleton the per-epoch counts runners share.

`run`

### `src/continuum_swr_replay/analysis/event_tables/exclusion_labels.py`

The analysis-exclusion labels of the event, event x arm, event x patch and stop tables (``event_definition.analysis_exclusions``).

`exclusion_label_columns`, `attach_exclusion_labels`

### `src/continuum_swr_replay/analysis/event_tables/table_runner.py`

The runner parts the table drivers share.

`find_sessions`, `populate_behavioral_context_cache`, `refuse_to_clobber_complete_stop_table`, `build_stop_table_scope`, `read_disjoint_shards`, `table_rules`, `shards_rules`, `check_selected_event_sum`, `publish_replay_tables`

### `src/continuum_swr_replay/analysis/event_tables/visit_context.py`

Where an event or a stop lies relative to the well visits.

`window_visit_context`, `visit_context_of_samples`, `visit_intervals`, `stop_visit_columns`, `event_visit_columns`, `assign_visit_current_arm`

### `src/continuum_swr_replay/analysis/event_tables/visit_end_rule.py`

Rule 1 on a fetched session, for its session-cache entry: each visit's two ends and the poke bouts that decide them.

`entry_visit_ends`, `classify_session_bouts`

### `src/continuum_swr_replay/analysis/regression/validation/bam_comparison.py`

The interleaved iteration's fit of the mgcv comparison's Poisson data sets, and its agreement with ``bam`` (``scripts/checks/compare_interleaved_to_bam.py`` runs mgcv and prints the agreement; ``tests/analysis/regression/test_interleaved.py`` and ``test_per_response.py`` compare with the stored fits).

`fit_interleaved`, `agreement`

### `src/continuum_swr_replay/analysis/regression/validation/gam_comparison.py`

The shared fitter's fit of the mgcv comparison's data sets, and its agreement with ``gam`` (``scripts/checks/compare_regression_to_mgcv.py`` runs mgcv and prints the agreement; ``tests/analysis/regression/test_reml.py`` compares with the stored fits).

`fit_ours`, `agreement`

### `src/continuum_swr_replay/analysis/regression/validation/mgcv_data_sets.py`

The synthetic data sets of the mgcv comparisons, shared by ``compare_regression_to_mgcv.py``, ``compare_interleaved_to_bam.py`` and the tests: each is built from a fixed seed (:func:`make_data`), and the shared fitter fits it on one design (:func:`smooth_design`).

`find_rscript`, `stop_bins`, `bins_of`, `make_data`, `smooth_design`

### `src/continuum_swr_replay/analysis/regression/validation/reference_cases.py`

Reference cases of the shared regression fitter, and the rule that compares them.

`plain`, `differences`, `run`

### `src/continuum_swr_replay/analysis/replay_models/content/checks.py`

The goodness-of-fit checks of a fitted model of the content series.

`fitted_rows`, `clustered_ratio`, `CellAxis`, `residual_axes`, `cell_differences`, `calibration`, `dispersion`, `event_dependence`, `successive_overlap`, `summarize_successive_overlap`, `successive_overlap_chance`, `successive_cells_beside_chance`, `pair_class`, `arm_dependence`, `ContentChecks`, `content_checks`

### `src/continuum_swr_replay/analysis/replay_models/content/comparison.py`

The held-out log likelihood of the models of the content series, and the gains.

`compared_models`, `event_folds`, `score_events`, `heldout_scores`, `heldout_gains`, `gain_summary`

### `src/continuum_swr_replay/analysis/replay_models/content/content_weighted_rates.py`

Content-weighted rates: the observed event rate split by what the events represent.

`match_events_to_bins`, `content_weighted_rates`, `summarize_content_weighted_rates`

### `src/continuum_swr_replay/analysis/replay_models/content/design.py`

The content series' rows and design: what turns the cohort rows into one unit's rows and columns and its design (the models are ``models``, the fit ``fit``).

`previous_event_shares`, `with_previous_events`, `FittedCohort`, `fitted_cohort`, `within_event_deviation`, `value_within_event`, `relative_value`, `has_surprise`, `recency_mix`, `has_relative_value`, `centered_families`, `unit_centers`, `event_columns`, `unit_rows`, `refuse_event_level_columns`, `reference_arms`, `build_content_design`, `visits_since_last_visit`, `axis_name`, `axis_counts`

### `src/continuum_swr_replay/analysis/replay_models/content/family.py`

The content series' part of the series' runner (``series_runner``): its family (:data:`series_runner.FAMILIES` ``["content"]``, registered here) and its own stages, which its scripts (``scripts/replay_models/content/``) run.

`make_plan`, `cohort_piece`, `content_fit`, `content_fit_family`, `save_content_fit`, `load_content_fit`, `load_checked_content_fit`, `save_content_cohort`, `read_content_cohort`, `event_shares`, `rate_tables`, `session_bins`, `bins_source`, `session_ports`, `rates_piece`, `rate_summaries`, `summaries`

### `src/continuum_swr_replay/analysis/replay_models/content/fit.py`

The content series' fit: one model of one kind in every unit of the fit (:func:`fit_content_series`, :class:`ContentSeriesFit`), by the shared fitter.

`ContentSeriesFit`, `build_unit_design`, `fit_content_series`, `rebuild_designs`

### `src/continuum_swr_replay/analysis/replay_models/content/map_frame.py`

The common frame of the content maps: each analyzed event's content placed by the role each arm has for it.

`WellRoles`, `track_roles`, `visits_since_well_visit`, `visit_history`, `arms_by_role`, `content_by_role`, `animal_in_well_frame`, `frame_animal_xy`, `epoch_frame`

### `src/continuum_swr_replay/analysis/replay_models/content/map_outputs.py`

The stored content maps read for a figure: the drawn values of ``scripts/replay_models/content/draw_content_maps.py`` (``drawn_*.npz``, ``map_values.drawn_values`` and ``map_values.drawn_marks``), each page's columns by their titles, after the folder's manifest is checked.

`drawn_values_file`, `StoredMaps`, `content_maps_staleness`, `read_content_maps`

### `src/continuum_swr_replay/analysis/replay_models/content/map_readings.py`

Readings of the content maps, animal by animal.

`readings_per_animal`, `across_switch_per_animal`, `summarize_readings`

### `src/continuum_swr_replay/analysis/replay_models/content/map_values.py`

The values of the content maps: where the events' content lies in the common frame (``map_frame``), for each kind, at each step of a page's comparison.

`Cell`, `animals_with_events`, `even_share`, `content_shares`, `against_even`, `MapEvents`, `map_events`, `FrameView`, `strict_roles`, `frame_view`, `against_same_arm`, `MapPage`, `RecencyPage`, `frame_note`, `content_map_pages`, `check_reward_onset`, `drawn_values`, `by_animal_values`, `animal_mark`, `drawn_marks`, `coarser_log`

### `src/continuum_swr_replay/analysis/replay_models/content/models.py`

The content series: which arms a non-local event represents, one model for each question.

`by_place`, `ContentModel`, `model_spec`, `previous_event_columns`, `model_term_pairs`, `model_terms`

### `src/continuum_swr_replay/analysis/replay_models/content/noise.py`

The noise of the content series' simulated shares, calibrated to the real events' concentration.

`NoiseParameters`, `n_bins`, `draw_shares`, `length_bin_labels`, `concentration_statistics`, `concentration_sd`, `calibrate_noise`

### `src/continuum_swr_replay/analysis/replay_models/content/plain_shares.py`

Observed content shares over a visit's clocks: the model-free companion of the reward-effect curve.

`arm_classes`, `event_class_shares`, `share_cells`, `observed_shares`, `summarize_observed_shares`, `observed_count_shares`, `summarize_observed_count_shares`, `first_cell_ends`, `merge_first_cells`, `stacked_class_shares`, `mean_class_arms`, `even_class_share`, `drawn_first_cell_ends`, `merge_drawn_first_cells`, `class_share_in_cell`, `recency_cells`, `observed_recency_shares`, `summarize_observed_recency_shares`

### `src/continuum_swr_replay/analysis/replay_models/content/readings.py`

The read stage's tables of a stored content series fit, and the comparison of the two full models over the summaries: the content series' readings that its runner (``series_runner``, ``scripts/replay_models/content/``) reaches.

`reading_tables`, `fitted_share_tables`, `share_tables`, `model_comparisons`

### `src/continuum_swr_replay/analysis/replay_models/content/simulation.py`

A simulated response for the content series: each event's nine shares drawn on the real rows from a planted truth.

`arrival_curve`, `leaving_curve`, `Scenario`, `AnimalContext`, `animal_context`, `term_values`, `linear_predictor`, `expected_shares`, `visit_deviation`, `draw_response`, `truth_table`

### `src/continuum_swr_replay/analysis/replay_models/content/summaries.py`

The content series' values and curves, per unit of the fit and over units.

`unit_estimands`, `day_levels`, `clock_curves`, `place_clock_rows`, `place_clock_curves`, `reward_effect_rows`, `reward_effect_curves`, `drift_curves`, `value_curves`, `lag_curves`, `familiarity_curves`, `recency_curves`, `count_effect_curves`, `compare_models`

### `src/continuum_swr_replay/analysis/replay_models/content/well_replay_rates.py`

How often each well is replayed, by the visits since the animal was last there.

`well_visits`, `well_replay_rates`, `well_replay_slopes`, `summarize_well_replay_rates`, `summarize_well_replay_slopes`

### `src/continuum_swr_replay/analysis/replay_models/content_cohort.py`

The content series' cohort step: the rows of the non-local events, one per event and track arm, with the arms' roles and covariates, from the event-arm table, the port experiences and the rate series' visit table.

`session_rows`, `ContentCohort`, `leave_out_not_at_risk`, `reference_log_duration`, `missing_counts`, `assign_roles`, `assign_places`, `check_candidates`, `arm_reward_lags`, `arm_visit_lags`, `left_patch_of`, `next_patch_of`, `first_visit`, `content_rows`

### `src/continuum_swr_replay/analysis/replay_models/content_rates.py`

The observed rate of content by place: how much content of each kind falls on each place per at-risk second.

`observed_content_rates`, `observed_count_content_rates`, `count_rate_ratios`

### `src/continuum_swr_replay/analysis/replay_models/declared_tests.py`

The two kinds of non-local event and their difference.

_No module-level public symbols._

### `src/continuum_swr_replay/analysis/replay_models/fit_by.py`

The units every behavior model is fitted at: one declaration.

_No module-level public symbols._

### `src/continuum_swr_replay/analysis/replay_models/mpfc/checks.py`

The goodness of fit of a day fit of the mPFC series.

`nearest_event_lags`, `Axis`, `day_axes`, `own_lag_axis`, `cell_rows`, `expected_counts`, `residual_table`, `time_rescaling`, `DayChecks`, `day_checks`, `check_values`, `residual_curves`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/comparison.py`

The held-out comparison of the mPFC series' models: per cell, on blocks of visits.

`comparison_table`, `models_of`, `compared_models`, `day_folds`, `fold_boundary_counts`, `event_window`, `clamp_arrival`, `heldout_scores`, `progress_line`, `refused_cells`, `heldout_gains`, `day_gains`, `animal_gains`, `gain_summary`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/day_reader.py`

What Figure 7 reads of each day of an mPFC series run, beside the run's summary tables (``run_reader.read_run``): each day's cohort file, one day at a time, and the checks' ``cells`` tables, with each kind's events and each unit's events and rate (:func:`read_days`); and the days of the units it draws, with the checks' ``residuals`` and each unit's example made by ``event_rasters.make_example`` (:func:`read_examples`).

`DaysReading`, `load_day`, `read_days`, `read_examples`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/design.py`

The mPFC series' design of a recording day and model.

`KernelColumns`, `epoch_slices`, `kernel_pairs`, `centered_weights`, `kernel_columns`, `share_columns`, `OwnHistory`, `PreparedDay`, `prepare_day`, `DayTransforms`, `DayDesign`, `place_columns`, `place_arms`, `build_day_design`, `place_shares_left_out`, `design_transforms`, `design_collinearity`, `RowsAt`, `design_at`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/event_rasters.py`

One mPFC cell's spikes around the events of a set, event by event: what Figure 7's example rasters draw (``scripts/figures/generate_figure07.py``).

`EventRaster`, `silent_epochs`, `rows_in_cell_fit`, `cell_fit_slices`, `event_raster`, `events_reaching_by_epoch`, `lag_rates`, `fitted_lag_rate`, `joined_lag_rates`, `Example`, `kinds_reaching_by_epoch`, `make_example`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/example_cells.py`

Which mPFC cells Figure 7 shows, by a stated rule (the figure, ``scripts/figures/generate_figure07.py``): the example cells of panel a and the gallery of candidates, and the order of the cells in the images of panel b.

`cell_patterns`, `candidates`, `image_order`, `ripple_patterns`, `ripple_candidates`, `ripple_pattern_counts`, `response_strength`, `strong_eligibility`, `strong_groups`, `strong_columns`, `strong_examples`, `pattern_order`, `cell_event_counts`, `example_table`, `ripple_table`, `strong_table`, `ExampleSelection`, `mark_in_figure`, `select_examples`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/family.py`

The mPFC series' part of the series' runner (``series_runner``): its family (:data:`series_runner.FAMILIES` ``["mpfc"]``, registered here) and the stages that make its days and fits, which its scripts (``scripts/replay_models/mpfc/``) run; the reading and assessing stages are in ``stages``.

`days`, `day_keys`, `planned_parent`, `heldout_full_models`, `heldout_full_parent`, `depends_on`, `pieces`, `cohort_path`, `checks_dir`, `dropped_reach_of`, `save_cohort`, `cohort_format_staleness`, `cohort_file`, `truth_files`, `truth_path`, `fit_path`, `heldout_full_fit_path`, `prepared_day`, `read_cohort`, `Inputs`, `source_record`, `epoch_nonlocal_rows`, `real_day_rows`, `load_inputs`, `inputs`, `visit_settings`, `fit_settings`, `plan_parser`, `planned_days`, `search_settings`, `make_plan`, `cell_choice`, `cohort_piece`, `fit_piece`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/fit.py`

The mPFC series' fit of a recording day and model.

`baseline_columns`, `DaySearch`, `DayFit`, `fit_day`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/io.py`

What the mPFC series' runner stores and reads: the cells a run fits, the stored day fits, the reading tables of one fit, the summaries of a run, and the readings joined to their planted truth, and the held-out summary of a cross-validation run.

`responding_cells_of`, `CellChoice`, `cell_rates_hz`, `day_cell_rates`, `choose_cells`, `given_cells`, `subset_cells`, `fit_family`, `refuse_pickle`, `own_column_sums`, `save_day_fit`, `StoredDayFit`, `read_day_fit`, `load_day_fit`, `load_checked_day_fit`, `cell_table`, `penalty_table`, `design_table`, `reading_tables`, `units_at_rate`, `summary_tables`, `plain_summary_tables`, `cell_truth`, `population_truth`, `response_truth`, `heldout_summary`, `heldout_comparison`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/models.py`

The mPFC series' table of models: the axes and bases, the terms, the models.

`lag_cells`, `start_column_of`, `checked_transform`, `check_orthonormal`, `check_zero_at`, `checked_eigenbasis`, `kernel_basis`, `penalty_eigenbasis`, `own_basis`, `KernelTerm`, `PlaceTerm`, `place_contrast`, `OwnHistoryTerm`, `kernel_key`, `place_key`, `default_settings`, `MpfcModel`, `on_base`, `model_of`, `model_terms`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/plain_responses.py`

Observed firing around the events, with nothing fitted: the model-free companion of the mPFC series' kernels.

`MatchedWindows`, `matched_windows`, `event_states`, `peri_event_rates`, `plain_differences`, `plain_curves`, `reindex_by`, `build_theta_design`, `fit_theta_modulation`, `theta_phase_modulation`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/readings.py`

What is read from one fit of the mPFC series (a ``fit.DayFit``).

`fit_key`, `kernel_curves`, `kernel_difference_curves`, `own_history_curves`, `clock_row_counts`, `clock_curves`, `simple_values`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/rows.py`

The rows, the cells and the event sets of the mPFC series, for one recording day.

`day_of`, `row_centers`, `epoch_codes`, `event_epochs`, `day_cells`, `spike_counts`, `history_lags`, `lead_in_bins`, `epoch_rows`, `recency_centers`, `nonlocal_event_sets`, `artifact_dropped_events`, `dropped_reach`, `swr_without_non_local`, `matched_event_sets`, `with_matched_sets`, `lfp_event_sets`, `swr_at_lfp_start`, `EpochInputs`, `DayRows`, `keep_rows`, `day_rows`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/run_reader.py`

The one reader of an mPFC series run and the held-out stage of its cross-validation: Figure 7 (``scripts/figures/generate_figure07.py``) and the mpfc summary (``reported/mpfc/series.py``) read through it, so that the figure and the numbers it shows read a run the same way.

`Table`, `pinned_folders`, `RunReading`, `read_heldout`, `read_run`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/simulation.py`

A simulated response for the mPFC series: each cell's spikes drawn on the real rows of a recording day from a planted truth.

`OwnHistoryShape`, `Nuisance`, `PlantedResponse`, `Scenario`, `spike_uniforms`, `lead_in_uniforms`, `ResponseCells`, `PlantedDay`, `plant_day`, `log_rate_without_history`, `poisson_quantile`, `HistorySupport`, `history_support`, `forward_counts`, `SimulatedDay`, `draw_response`, `TruthTables`, `truth_table`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/stages.py`

The mPFC series' stages that read and assess a run's stored fits, which its scripts ``read_mpfc_series.py`` and ``assess_mpfc_series.py`` (``scripts/replay_models/mpfc/``) run on the shared runner's pieces (``series_runner``, the family ``mpfc`` of ``family``):

`plain_tables`, `plain_piece`, `read_piece`, `truth_of`, `truth_tables`, `cell_counts`, `cell_rates_of`, `rate_tag`, `rate_of_tag`, `summary_folder`, `plain_summary`, `summarize_piece`, `heldout_full_fit_piece`, `heldout_piece`, `heldout_tables`, `heldout_days_read`, `heldout_summary_piece`, `check_tables`, `checks_piece`, `checks_summary_tables`, `checks_summary_piece`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/summaries.py`

The readings of the mPFC series over cells, recording days and animals.

`cell_curves_by_day`, `cell_sd_by_day`, `responding_cells`, `responding_share_by_day`, `peak_of_curve`, `peak_times`, `peak_times_by_day`, `weighted_term`, `kind_similarity_by_day`, `peak_time_histogram`, `cell_values_by_day`, `penalty_states_by_day`, `curves_over_animals`, `values_over_animals`, `spread_of_days`, `beside_variants`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/validation/mgcv_comparison.py`

Our side of the comparison of the mPFC series' fits with mgcv, and the comparison.

`pieces`, `make_day`, `block_names`, `readings`, `linear_predictor`, `deviance`, `worse`, `scores_at`, `one_cell`, `fixed_log_penalties`, `fit_ours`, `export`, `null_checks`, `setup`, `line_points`, `jobs_of`, `job_id`, `mgcv_log_penalties`, `fixed_agreement`, `reml_agreement`, `curvature`, `pooled_lines`, `stacked_agreement`, `fixture`

### `src/continuum_swr_replay/analysis/replay_models/mpfc/validation/synthetic_days.py`

Synthetic recording days for the mPFC series' tests and its check against mgcv (``scripts/checks/compare_mpfc_series_to_mgcv.py``): the rows, event sets and cells ``rows.day_rows`` gives, made by hand, and Poisson spike counts drawn from planted terms.

`day_rows`, `spikeless_lead_in`, `lead_in`, `bump`, `summed_kernel`, `with_counts`, `close_visits`, `planted_day`

### `src/continuum_swr_replay/analysis/replay_models/observed_cells.py`

The observed cells of the visit clocks, nothing fitted: the cohort's bins binned into cells of the arrival and leaving clocks and reward states, each animal's totals and rates in a cell, and the helpers that walk a table of one row per animal and cell.

`cells_over_animals`, `interval_columns`, `animals_without`, `no_rate_reasons`, `with_rates`, `axis_cells`, `bin_cells`, `cell_totals`

### `src/continuum_swr_replay/analysis/replay_models/rate/checks.py`

The goodness-of-fit checks of a fitted model of the visit rate series.

`SeriesChecks`, `fitted_bins`, `ResidualAxis`, `residual_axes`, `residual_table`, `series_checks`

### `src/continuum_swr_replay/analysis/replay_models/rate/comparison.py`

The held-out log likelihood of the models of the rate series, and the gains.

`compared_models`, `score_rows`, `heldout_rows`, `heldout_gains`, `gain_summary`, `heldout_tables`, `read_rate_heldout`

### `src/continuum_swr_replay/analysis/replay_models/rate/condition_rasters.py`

Event rasters of the well visits for each question of the rate series, with the observed rates under them: working views of a rate series run for the lab, not a paper figure.

`lag_cells`, `past_event_ends`, `AnimalTables`, `animal_tables`, `join_animals`, `animal_codes`, `within_animal_parts`, `value_steps`, `RasterPage`, `condition_pages`, `sample_visits`, `count_starts`, `ConditionRates`, `condition_rates`, `mean_of_animals`, `sample_past_events`, `after_event_pairs_of`, `AfterEventRates`, `after_event_rates`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_history.py`

The event-history terms of the visit rate series (``B5``, ``B6``).

`flat`, `on_axis`, `with_empty_history`, `history_smooth`, `history_cells`, `past_event_ends`, `first_of_each_end`, `history_counts`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_kind_model.py`

The kind given an event: a Bernoulli model of SWR against No SWR.

`kind_cohort_from`, `kind_axis_counts`, `support_actions`, `fit_event_kind`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_rasters.py`

Event rasters of the rate series' rows: each well visit's events, the way spike rasters are drawn, and the visits pooled into a density image (the lead, 2026-12-02: "a raster plot like representation ...

`visit_events`, `pool_density`, `choose_example_session`

### `src/continuum_swr_replay/analysis/replay_models/rate/event_rule_drop.py`

The drop of the rate before leaving that the event rule alone gives.

`bin_rooms`, `event_durations`, `lost_share`, `expected_drop`, `drop_over_animals`, `drop_contrast`

### `src/continuum_swr_replay/analysis/replay_models/rate/family.py`

The rate series' part of the series' runner (``series_runner``): its family (:data:`series_runner.FAMILIES` ``["rate"]``, registered here) and its own stages, which its scripts (``scripts/replay_models/rate/``) run.

`design_cohort`, `rate_fit`, `cohort_piece`, `simulated_cohort_piece`, `save_drawn_events`, `write_cohorts`, `reading_tables`, `drop_table`, `rates_piece`, `summaries`

### `src/continuum_swr_replay/analysis/replay_models/rate/fit.py`

The fit of the visit rate series: one model of one kind in every unit of the fit.

`axis_counts`, `SeriesFamily`, `model_reads`, `model_rows`, `unit_rows`, `PreparedCohort`, `prepare_cohort`, `VisitRateFit`, `build_unit_design`, `fit_visit_rate`, `rebuild_designs`

### `src/continuum_swr_replay/analysis/replay_models/rate/forward_draw.py`

Non-local events of the two kinds drawn forward in time, on the decode's 2 ms grid, with history and a shared risk set.

`Planted`, `lognormal_duration`, `quantile_duration`, `draw_events`

### `src/continuum_swr_replay/analysis/replay_models/rate/io.py`

What a runner of the visit rate series needs beside the models: a fit and a cohort on disk, and the rows of the kind model from the two kinds' cohort rows.

`family_digest`, `rate_fit_family`, `save_fit`, `load_fit`, `load_checked_fit`, `save_cohort`, `read_cohort`

### `src/continuum_swr_replay/analysis/replay_models/rate/model_checks.py`

Point-process checks of a fitted event-rate model, on a generic bin frame.

`grid_hazard`, `rescaled_intervals`, `rescaled_autocorrelation`, `time_rescaling_check`, `cumulative_residuals`, `binned_residuals`, `isi_autocorrelation_window`

### `src/continuum_swr_replay/analysis/replay_models/rate/models.py`

The visit rate series: event starts during the well visits, one model for each question.

`first_visit`, `recency_columns`, `well_columns`, `well_terms`, `NotBuiltError`, `SeriesModel`, `model_spec`, `on_b4`, `timing_atoms`, `terms_of`, `model_terms`, `require_weak_penalty`, `build_visit_rate_design`

### `src/continuum_swr_replay/analysis/replay_models/rate/plain_rates.py`

Plain rates of each kind: events per at-risk second inside the well visits.

`session_counts`, `plain_rates`, `summarize_plain_rates`, `summarize_rate_ratio`, `observed_rates`, `observed_count_rates`, `summarize_observed_count_rates`, `summarize_observed_rates`, `window_rates`, `cell_rate_ratios`, `visits_at_risk_shares`

### `src/continuum_swr_replay/analysis/replay_models/rate/readings.py`

What is read from one fit of the visit rate series on the model's own terms.

`probe`, `reward_effect_rows`, `history_curve_rows`, `slope_readings`, `count_effect_rows`

### `src/continuum_swr_replay/analysis/replay_models/rate/simulation.py`

A simulated response for the rate series: events of both kinds drawn forward in time on the real visits, with a planted truth.

`arrival_curve`, `history_kernel`, `history_kernel_roughness`, `Scenario`, `Scales`, `scales_of`, `planted_log_ratio`, `visit_term_rng`, `visit_rng`, `step_log_ratio`, `draw_session`, `table_events`, `truth_table`, `simulated_cohort`

### `src/continuum_swr_replay/analysis/replay_models/rate/summaries.py`

The visit rate series' curves and values, per unit of the fit and over units.

`axis_count_table`, `model_estimands`, `unit_estimands`, `clock_curves`, `drift_curves`, `recency_curves`, `value_curves`, `lag_curves`, `history_curves`, `reward_effect_curves`, `count_shape_curves`, `count_effect_curves`

### `src/continuum_swr_replay/analysis/replay_models/rate/validation/measures.py`

The measures of the rate series' validation, read from stored data sets.

`wilson`, `run_record`, `has_data`, `unit_readings`, `with_truth`, `per_curve`, `exclusion`, `recovery`, `along_axis`, `no_value`, `over_animals`, `over_animals_measures`, `tables`

### `src/continuum_swr_replay/analysis/replay_models/rate/visit_covariate_gate.py`

The collinearity gate of the rate series: the covariates alone, before a fit.

`GateResult`, `recording_day_index`, `model_curve_bases`, `collinearity_gate`, `missing_counts`, `scale_reference`, `check_in_visit_timing`, `session_visits`, `add_products`, `missing_by_reason`, `gate_tables`

### `src/continuum_swr_replay/analysis/replay_models/series_comparison.py`

The held-out comparison of a series' models: one harness for every family.

`own_terms`, `with_needing`, `left_out`, `drop_one`, `adjusted_pair`, `group_models`, `Comparison`, `series_comparisons`, `variant_comparisons`, `group_comparison`, `check_penalties`, `HeldoutSettings`, `visit_folds`, `session_folds`, `Scored`, `GainColumns`, `terms_left_out`, `HeldoutFamily`, `fold_fit`, `fold_rows`, `clamp_arrival_to_training`, `heldout_scores`, `heldout_fold_scores`, `refuse_models_never_fitted`, `refused_fold_fits`, `nesting_error`, `heldout_gains`, `gain_summary`, `kind_difference_gains`, `day_spread`, `select_terms`

### `src/continuum_swr_replay/analysis/replay_models/series_form.py`

The form both behavior model series share: the rate series (``rate.models``) and the content series (``content.models``).

`arrival_n_basis`, `curve_applies`, `recency_grid_cells`, `VisitRateSettings`, `optional_seconds`, `exclusion_reasons`, `TermDefinition`, `clock_basis`, `clock_smooth`, `count_smooth`, `value_smooth`, `lag_functional`, `drift_smooth`, `recency_smooth`, `value_cells`, `with_given_penalties`, `BaseSeriesModel`, `joint_terms`, `series_models`, `variant`, `term_curve_names`, `curve_terms`, `state_index`, `clock_cells`, `drawn_clock_end_s`, `in_drawn_range`, `observed_cells`, `even_cells`, `clock_grid`, `drift_grid`, `drift_cells`, `cell_index`, `grid_cells`, `quantile_cells`, `category_cells`, `outcome_columns`, `no_value`, `no_value_reason`, `fit_not_kept`, `term_left_out`, `coefficient_left_out`, `unit_columns`, `pooled_units`, `unit_keys`, `model_settings`, `resolve_animal_fit`

### `src/continuum_swr_replay/analysis/replay_models/series_io.py`

The store of the rate and content series: a cohort and a fit, each a JSON header and parts in open formats (:func:`save_cohort`, :func:`load_cohort`, :func:`save_fit`, :func:`read_fit`, :func:`load_fit`).

`FitFamily`, `StoredCohort`, `StoredFit`, `models_digest`, `model_entry`, `model_from_entry`, `settings_entry`, `settings_from_entry`, `check_rules_selection`, `cohort_rules`, `require_current_rules`, `require_fit_rules`, `StoredRows`, `save_cohort`, `load_cohort`, `save_fit`, `fit_header`, `read_fit`, `load_fit`

### `src/continuum_swr_replay/analysis/replay_models/series_readings.py`

The readings both behavior model series share: each unit's curve with its bands, and every reading over the units.

`FitOfASeries`, `count_effect_table`, `count_shape_table`, `event_averaged_value`, `fit_records`, `event_time_estimands`, `estimand_row`, `curve_name`, `probe_frame`, `term_rows`, `curve_rows`, `level_plus_curve_rows`, `value_curve_rows`, `lag_curve_rows`, `settings_id`, `reasons`, `summarize_estimands`, `drawn_range`, `CurveBand`, `band_over`, `unit_curve_rows`, `point_column`, `curve_over_animals`, `spread_over_days`, `ratio_from_log`, `as_ratio`, `curve_peak`, `curve_trough`, `curve_at`, `points_band_excludes`, `nearest_points`, `curve_contrast_units`, `summarize_curve_contrasts`, `units_table`, `summaries`, `with_days_reaching`

### `src/continuum_swr_replay/analysis/replay_models/series_run_reader.py`

The one reader of a model series run (rate, content and mPFC): the figures (Figures 4 to 7, the supplements S4 and S5) and the summary builders (``reported/behavior``, ``reported/mpfc``) read a run's stored tables through it, so that a figure and the numbers it shows refuse the same runs.

`read_summaries`, `read_heldout_scores`, `check_same_fits`, `check_complete`, `summary_paths`, `heldout_paths`, `read_heldout`, `only_heldout_dir`, `series_run`, `rules_staleness_of_run`, `stored_fit_files`, `verified_fits_staleness`, `model_terms_staleness`, `series_run_staleness`

### `src/continuum_swr_replay/analysis/replay_models/series_runner.py`

The runner of the model series (rate, content and mPFC): the plan of a run, the families, and the stages every family shares.

`Response`, `require_response_allowed`, `models_of`, `Family`, `animal_truth`, `no_dependency`, `heldout_parents`, `lazy`, `stage_scripts`, `fit_statuses`, `Plan`, `plan_settings`, `run_folder`, `write_plan`, `read_plan`, `require_code`, `pieces`, `summarize_checks`, `write_parquet`, `input_hashes`, `check_inputs`, `provenance`, `planned_sources`, `completeness`, `gathered`, `run_stage`, `manifest`, `heldout_tag`, `tag_models`, `tag_penalties`, `tag_folds`, `write_tag_models`, `read_tag_models`, `plan_parser`, `make_plan`, `run_admin`, `add_heldout_arguments`, `heldout_settings`, `heldout_full_fit_pieces`, `heldout_full_fit_path`, `heldout_full_fit_piece`, `heldout_full_fits`, `heldout_piece`, `heldout_units_read`, `heldout_summary_piece`, `require_planned_models`, `start_stage`, `require_collinearity_allowed`, `fit_piece`, `write_tables`, `write_cohort`, `read_cohort`, `read_piece`, `write_summaries`, `summarize_piece`, `checks_piece`, `checks_summary_piece`, `command_parser`, `stage_main`, `verify_fits`

### `src/continuum_swr_replay/analysis/replay_models/stored_designs.py`

The designs of a stored fit of the rate or content series, built again and checked.

`RebuiltUnit`, `unit_penalties`, `rebuild_units`, `check_unit`, `check_unit_terms`, `rebuilt_designs`, `checked_designs`, `load_stored_fit`

### `src/continuum_swr_replay/analysis/replay_models/visit_cohort.py`

The cohort step of the model series: one session's rows of one kind, the in-visit bins of the visit time-bin design, from the session's tables.

`lag_lists`, `history_columns`, `CohortRows`, `cohort_rows_tables`, `cohort_rows_from_tables`, `bins_and_events`, `cohort_rows`, `session_visit_covariates`, `not_at_risk_starts`, `run_excluded_time`

### `src/continuum_swr_replay/analysis/replay_models/visit_covariates.py`

The visit covariates of the rate and content series: one row per analyzed well visit.

`evidence_count`, `next_choice_relative_value`, `trials_since_previous_visit`, `visits_since_patch_entry`, `visits_until_patch_switch`, `visit_covariates`, `attach_port_beliefs`, `attach_visit_covariates`

### `src/continuum_swr_replay/analysis/replay_models/visit_design.py`

The well-visit time-bin design of the event-rate models.

`interval_coverage_by_bin`, `visit_timebins`, `past_events_in_visit`

### `src/continuum_swr_replay/analysis/replay_models/visit_influence.py`

The visit-influence check of a behavior model's fit, shared by the families.

`not_checked`, `visit_influence`

### `src/continuum_swr_replay/analysis/replay_models/visit_tables.py`

The visit rate and content series' input tables under the data root, read once per process (no database).

`register_analyzed_keys`, `analyzed_without_rows`, `epoch_id`, `read_session_table`, `Tables`, `cached_experiences`, `load_tables`, `read_event_arms`, `register_reference_log_duration`, `ContentTables`, `session_not_at_risk`, `load_content_tables`

### `src/continuum_swr_replay/decoding/encoding_model.py`

A saved decode's fitted clusterless encoding model, read back for reuse.

`load_clusterless_encoding_model`, `clusterless_encoding_model`, `check_marks_match_encoding`, `interior_bin_distances_cm`

### `src/continuum_swr_replay/decoding/fit.py`

The decode fit: a runner's record, its detector, the fit and the files it writes.

`DecodeRunner`, `algorithm_params`, `create_detector`, `linear_environment`, `perform_decoding`
