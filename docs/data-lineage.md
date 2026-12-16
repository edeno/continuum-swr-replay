# Data lineage

Where the data comes from and where each stage writes, from the recordings to
the numbers in the paper. [reproduce.md](reproduce.md#the-full-rebuild) gives
the order to run the stages in; this page gives what each one reads and writes.

Paths below are relative to the processed-data root, `$CSR_PROCESSED_DATA_DIR`
if it is set, else the checkout's `Processed-Data/`
(`continuum_swr_replay.paths`). Use the functions there to build a path, not a
hand-joined string. Nothing under the root is committed.

## Recordings and cohort

- **NWB files and the Spyglass database.** The raw data are NWB files from five
  rats (chimi, j16, peanut, senor, wilbur), read through the lab's Spyglass
  database. `NWB_FILES` in `src/continuum_swr_replay/data_loaders/constants.py`
  lists every file the loaders search. `load_data` reads position, spikes, LFP
  and task events from the Spyglass tables listed in
  [development.md](development.md#data-integration-with-spyglass).
- **Cohort.** Which run epochs are analyzed is decided by the epoch register,
  `src/continuum_swr_replay/data_loaders/epoch_register.csv`, one row per epoch
  with its status and the reason for every exclusion
  ([epoch_register.md](epoch_register.md)). Every stage reads it; no stage globs
  a folder to find epochs.

## Stages

Every output folder a paper figure or summary reads, with its writer (under
`scripts/`) and its readers. Steps are those of
[reproduce.md](reproduce.md#the-full-rebuild). A figure is named by its number
(S1 to S5 are the supplements); "events summary", "detection summary",
"behavior summary" and "mPFC summary" are `paper/reported/<name>.json`.

| Output (under the root) | Written by | Read by |
| --- | --- | --- |
| `artifact_intervals/<run id>/` | `detection/run_artifact_detection.py` (step 2) | the SWR source: every detector, decode and analysis (pin `ARTIFACT_INTERVALS_RUN`) |
| `replay_detection_comparison/swr/<run id>/` (Kay, Karlsson, Yu, Zugaro) | `detection/run_swr_detection.py` (2) | the SWR source (pin `SWR_INVENTORY_RUN`) |
| `{epoch_id}_results.nc`, `_detector.pkl`, `_environment.pkl`, `_80_data_over_time.pkl` | `decoding/run_decoding_bandit.py` (3) | the tables, every detector comparison and event measurement, Figures 2 to 4, S2 to S5 |
| `replay_content/{event,event_arm,event_patch,event_sequence,stop,qvals}_table.parquet`, `_session_cache/` | `tables/prepare_replay_content_data.py`, `behavior/build_qvals_table.py` (4) | the model series, the event measurements and evidence runs, Figures 2 to 4, S3, S5 |
| `replay_detection_comparison/carey/<run id>/` | `detection/run_carey_detection.py` (5a) | the inventory comparison |
| `replay_detection_comparison/memoryless/<run id>/` | `detection/run_memoryless_detection.py` (5b) | the inventory comparison, the event features run; the detection summary (pilot epoch, pin `MEMORYLESS_PILOT_RUN`) |
| `replay_detection_comparison/inventory/<run id>/` | `detector_comparison/run_inventory_comparison.py` (5c) | the event features run, `measure_exposure_in_well_visits.py` |
| `replay_detection_comparison/event_features/<run id>/` (and `*_state_shares.parquet`) | `detector_comparison/run_event_features.py` (5d), `add_state_shares.py` (5e) | Figure 2 c and e (pin `EVENT_FEATURES_RUN`); the per-epoch measurements of step 9 (they check each decode against it; pin `STATE_SPACE_FEATURES_RUN` or flag `--event-features-run`); the events summary |
| `nonlocal_exposure_in_well_visits/` | `detector_comparison/measure_exposure_in_well_visits.py` (5f) | the events summary |
| `decoder_quality/` | `decoding/measure_decoder_quality.py` (6) | S2 d, S2 e; the events summary |
| `paper/reported/inputs/detection/detection_{sweep,controls,heldout}_summary.csv` (tracked) | `detection/sweep_memoryless_detection.py`, `sweep_memoryless_controls.py`, `detector_comparison/sweep_memoryless_heldout.py` (7) | S1 b to d (the sweep); the detection summary |
| `paper/reported/inputs/detection/memoryless_comparison_recording.json` (tracked) | `figures/generate_supp_figure01.py` (7) | the detection summary |
| `event_nonlocal_restriction/` | `event_evidence/score_nonlocal_restriction.py` (8.1) | `measure_bin_facts.py`, `detect_heldout_events.py`, `sum_nonlocal_restriction_windows.py`; Figure 2 k, S2 j and m; the events summary |
| `event_bin_facts/` | `event_evidence/measure_bin_facts.py` (8.2) | `detect_heldout_events.py`, `sum_nonlocal_restriction_windows.py`; Figure 2; the events summary |
| `event_participation/` | `event_evidence/measure_event_participation.py` (8.3) | `score_tetrode_holdout.py`, `score_event_likelihood_advantage.py`, `sum_nonlocal_restriction_windows.py`; Figure 2 h; the events summary |
| `event_nonlocal_restriction_heldout_events/` | `event_evidence/detect_heldout_events.py` (8.4) | Figure 2 k, S2 j and m; the events summary |
| `event_tetrode_holdout/` | `event_evidence/score_tetrode_holdout.py` (8.5) | `sum_nonlocal_restriction_windows.py`; Figure 2 j, S2 i; the events summary |
| `event_nonlocal_restriction_windows/` | `event_evidence/sum_nonlocal_restriction_windows.py` (8.6) | the events summary |
| `event_likelihood_advantage/` | `event_evidence/score_event_likelihood_advantage.py` (8.7) | the events summary |
| `_refresh_<date>/state_evidence/` (pin `STATE_EVIDENCE_RUN`; the split `nl_bouts_by_swr*`) | `event_evidence/run_state_evidence.py`, `split_state_evidence_by_swr.py` (8.8) | `summarize_state_calibration_in_visits.py`; the detection and events summaries |
| `state_calibration_in_visits/` | `event_evidence/summarize_state_calibration_in_visits.py` (8.8) | S2 a; the events summary |
| `event_spike_evidence/<epoch>/` | `event_evidence/analyze_event_spike_evidence.py --all --jobs N` (8.9) | `measure_ripple_class_structure.py analyze`; the events summary |
| `example_session/<epoch_id>/` | `decoding/store_example_session.py` (9) | Figure 2 a and b, S3 a |
| `event_trigger_windows/` | `event_properties/measure_trigger_windows.py` (9) | Figure 2 g, S2 b and j; the events summary |
| `nonlocal_by_signal/`, `state_by_signal/` | `event_properties/measure_nonlocal_by_signal.py`, `measure_state_by_signal.py` (9) | Figure 2 i, S2 h; the events summary |
| `brain_state_reference/` | `event_properties/measure_brain_state_reference.py` (9) | Figure 2 g; the events summary |
| `nonlocal_probability/`, `event_rule_sweep/` | `decoding/measure_nonlocal_probability.py`, `event_properties/sweep_event_rule.py` (9) | S2 c, S2 f; the events summary |
| `event_speed/` | `event_properties/measure_event_speed.py` (9) | Figure 3 a to d, S3 b; the events summary |
| `content_along_arms/` | `event_properties/measure_content_along_arms.py` (9) | S3 g; the events summary |
| `content_mass_along_arms/` | `event_properties/measure_content_mass_along_arms.py` (9) | Figure 3 e to g, S3 c to f and h; the events summary |
| `content_maps/` | `replay_models/content/draw_content_maps.py` (reads `content_mass_along_arms/`, the event table, the session cache and the decode frames) | the content maps, working views for the lab; no figure or summary reads them |
| `event_gamma/`, `event_gamma_trigger_windows/` | `event_properties/measure_event_gamma.py`, `measure_gamma_trigger_windows.py` (9) | S3 i and j; the events summary |
| `event_start_rest_theta/`, `event_content_place_rate/`, `ripple_class_structure/`, `event_property_bootstrap/` | `event_properties/measure_event_start_and_rest_theta.py`, `measure_content_place_rate.py`, `measure_ripple_class_structure.py`, `bootstrap_event_properties.py` (9) | the events summary |
| `replay_content/models_rate_series/<run>/` (with `heldout/<settings>/`) | `replay_models/rate/` (11), launched by `replay_models/launch_series.py` | Figures 4 and 6, S4; the behavior summary (pins `RATE_SERIES_RUN`, `RATE_SERIES_HELDOUT`) |
| `replay_content/models_content_series/<run>/` (with `heldout/<settings>/`) | `replay_models/content/` (11) | Figures 5 and 6, S5; the behavior summary (pins `CONTENT_SERIES_RUN`, `CONTENT_SERIES_HELDOUT`) |
| `replay_content/models_mpfc_series/<run id>__response-<response>/` | `replay_models/mpfc/` (11) | Figure 7; the mPFC summary (pins `MPFC_SERIES_RUN`, `MPFC_SERIES_HELDOUT`) |

`event_participation/` and the other per-epoch outputs that read the visits
(`nonlocal_by_signal/`, `state_by_signal/`, `event_trigger_windows/`,
`brain_state_reference/`, `decoder_quality/`) read the session cache of the table
build. The run id of a detector or comparison run is the first 12 characters of
the commit it ran at, with a seed when the runner takes one.

Two settings tie the decodes to the detector runs:
`ARTIFACT_INTERVALS_RUN` and `SWR_INVENTORY_RUN` in
`src/continuum_swr_replay/pinned_runs.py` name the artifact and
SWR runs every decode and every analysis reads. A decode refuses to start
without them. The rule for which time and which events are analyzed is
described in [development.md](development.md#canonical-per-event-classification-table).

The event, event × arm, event × patch, event sequence and stop tables share
event ids, and the qvals table joins to them, so they are rebuilt together; a
partial rebuild mis-joins silently
([development.md](development.md#canonical-per-event-classification-table)).

The stop, event, event × arm and event × patch tables
carry the well-visit columns, built from the port experiences of the behavioral
cache: the stop table's `well_visit_id`, `overlapping_visit_id`,
`visit_first_poke_in_s`, `visit_last_poke_out_s`, `in_visit_immobile_s`,
`visit_stretch_index` and `stop_end_kind`; the event table's
`time_since_visit_start_s`, `time_until_visit_end_s`,
`time_until_stretch_end_s` and `n_visits_arrived`, carried to the event × arm
and event × patch tables; and the event × arm table's
`log1p_n_known_visits_candidate_arm`
([covariate_dictionary.md](covariate_dictionary.md), F.5).

The canonical tables sit at the root of `replay_content/`, beside their
standardization references (`standardization_reference.json`,
`qvals_standardization_reference.json`). They are parquet: read and write them
through `continuum_swr_replay.tables.io` (`read_table` / `write_table`), never
`pd.read_pickle`; `read_table`, `read_attrs` and `table_exists` refuse a `.pkl`
path. Each model series stores its fits as pickles in its run folder's `fits/`
(`series_io.save_fit`) and reads them back through its stage scripts. Superseded
table pickles are kept under `_pickle_archive/`; nothing reads them. No library module or supported script binds
a root at import. The old upper-case names (`parameters.PROCESSED_DATA_DIR`,
`paths.REPLAY_CONTENT_DIR` and the rest) still resolve for notebooks,
but assigning one moves nothing: to redirect a run, set
`$CSR_PROCESSED_DATA_DIR`. A run folder's `manifest.json` names its inputs and
settings.

## From results to the paper

| Stage | Output (in the repository) | Written by |
| --- | --- | --- |
| Summaries | `paper/reported/<summary>.json` | `scripts/reported/summarize.py --summary <summary>` (`make summaries`) |
| Macros and inline values | `paper/reported_values.tex`; the `<!--v:…-->` values in `docs/` and `paper/` | `scripts/reported/emit_reported_values.py` (`make reported-values`) |
| Figures | `paper/figures/<topic>/` | `scripts/figures/` ([figure-pipeline.md](figure-pipeline.md)) |
| Manuscript | `paper/main.pdf` | `make manuscript` |

Each summary records the commit that built it and the SHA-256 of every file it
read (its `inputs` list), so a reported number can be traced to the files it
came from: under the root for the lab-data summaries, in the repository for the
survey summary. Each also records the code that built it, and is written only
from committed code. The trace is not yet exact for sets of input files, which
are recorded under a label (see "Summary input paths" in `TODO.md`).
