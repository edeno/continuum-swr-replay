# Scripts index

Analysis scripts grouped by domain, for example
`uv run python scripts/replay_models/rate/fit_rate_series.py --help`. A script runs from
any working directory: it imports the package (`continuum_swr_replay`) and reads and writes under the data root
(`$CSR_PROCESSED_DATA_DIR`, else `Processed-Data/`). Each script's docstring and
`--help` give its options, inputs and outputs; this index says what it is for.

**No script imports `scripts`.** Shared code belongs in the package, which a script
imports without putting the repository root on `sys.path`. Nothing under `scripts/` or
`src/` imports a module of `scripts/`; tests may import any script.
[`tests/repository/test_no_new_script_imports.py`](../tests/repository/test_no_new_script_imports.py)
enforces this for scripts, and
[`tests/repository/test_import_layering.py`](../tests/repository/test_import_layering.py) for `src/`.
The first test's `ALLOWED` table is the exception list, and it only shrinks; it
is empty.

**Importing a script changes no global state.** Logging, the matplotlib backend, the figure
style and warning filters are set in `main()`, never at module level, and no script edits
`sys.path` (`tests/repository/test_no_import_side_effects_in_scripts.py`).

A runner that computes on the CPU says so first thing in its `main`
(`default_jax_platforms("cpu")`), not when imported.

**The per-epoch runners' loops are in the package.** A runner that keeps one `manifest.json`
of per-epoch records (`run_swr_detection.py`, `run_carey_detection.py`,
`run_artifact_detection.py`, `run_event_features.py`) runs its epochs with
`runs.batch.run_epochs_on_cluster`, and `run_inventory_comparison.py`, serial, keeps its
records with `runs.batch.record_epochs`. The per-event runners of `event_evidence/` and
`measure_content_place_rate.py` write one record per epoch and gather the manifest from them
(`analysis/event_evidence/per_event_run.run`); the counts runners write one table over every epoch
(`analysis/event_tables/epoch_counts_run.run`).

**One rule for a failed epoch** (`docs/development.md`, "Reported numbers"). A record that is not
`ok` fails the run (`runs.batch.not_ok`); the SWR, Carey and artifact detectors keep one exception,
a `partial` record passes (`runs.batch.failed_detection`). A failed epoch does not stop the run: the
other epochs run, the manifest is written with the failed epochs' records (in a manifest's `failed`
field where it held no per-epoch records: the `event_properties/measure_*` runners that write one
table per epoch, the counts runners, `measure_brain_state_reference.py`, `sweep_event_rule.py`,
`measure_exposure_in_well_visits.py`, `measure_decoder_quality.py`), and the run exits with
`N epochs failed: ...` (`runs.per_epoch_run`). A requested epoch the register does not analyze is
refused before anything runs (`runs.io.requested_analyzed`). Only a complete run, every analyzed
epoch `ok` and no epoch restriction, removes the files of epochs outside the cohort.

## `decoding/` — the decoders
Step 1 after the lab's database: it decodes every analyzed epoch, and measures the decoders' quality; every later folder reads these decodes.
- `run_decoding_bandit.py` — continuum decoding for the bandit task (HPC/mPFC/OFC). With `--remake-frames <out>` it remakes the analyzed epochs' `_80_data_over_time.pkl` from the stored decodes on CPU (no cluster, no GPU) into `<out>`, with a manifest of digests, time and memory; `--check <out>` proves the remade frames differ from the stored ones only as the event rules allow (`docs/reproduce.md`, "Remaking the frames from the stored decodes"). The remake and its check are `analysis/detection/frame_remake.py`, the frame a decode writes `analysis/detection/decode_frame.py`; the script is their command line.
- `measure_decoder_quality.py` — each analyzed epoch's Local-state decoding error, state fractions (the immobile ones inside the well visits) and calibration curve, which the events summary reads.
- `store_example_session.py` — one epoch's ripple trace (the SWR source's) and HPC spikes, read once from the lab database with `load_data` and stored whole (`Processed-Data/example_session/<epoch_id>`, default the example session of `parameters`), which Figure 2's panels a and b draw beside the epoch's decode.
- `measure_nonlocal_probability.py` — each analyzed epoch's immobile time bins inside the well visits counted in 50 equal bins of non-local probability (`Processed-Data/nonlocal_probability`), for Figure 2's supplement, panel c, and the events summary's `nonlocal_probability_*` shares.

## `detection/` — the event detectors (Part 1)
Step 2: it detects artifacts, SWRs and replays on the epochs and on simulated recordings; the SWR source of the analyses and the detection summary come from here.
- `run_artifact_detection.py` — the artifact mask of every epoch's CA1 data (`docs/design/2026-10-09-artifact-detection.md`): reads each epoch's inputs, cuts them to the position span (`detection_inputs.position_span_samples`), calls `artifacts.detect.detect_artifacts` and writes the cores; the reference electrodes' LFP is read by `artifacts/lfp_inputs.py`.
- `run_swr_detection.py` — the four SWR inventories (Kay, Karlsson, Yu, Zugaro) for every epoch, on shared CA1 inputs: the driver and the Spyglass reads; the detection is `analysis/detection/swr_epoch.py` (`detect_swr_epoch`) and the Kay version check `analysis/detector_comparison/kay_version.py` (`epoch_kay_check`).
- `run_carey_detection.py` — the Hilbert configuration of the Carey et al. (2019) code, with its theta and single-channel rules (not the published detection; differences in `docs/design/replay_detection_comparison/overview.md`, "Inventory 8, Carey"), the fifth SWR definition, for every analyzed epoch: the driver; the detection is `analysis/detection/carey_epoch.py` (`detect_carey_epoch`).
- `run_memoryless_detection.py` — the Widloski & Foster sliding-window detector on each HPC epoch's saved decode: the driver (the loop, the outputs, the epoch's record and the manifest); which epochs run and one epoch's detection are `analysis/detection/memoryless_sequence/recorded_epoch.py` (`find_epochs`, `detect_recorded_epoch`), the run's settings and known limits `memoryless_sequence/run_settings.py`, the detector is `analysis/detection/memoryless_sequence/`, and its GPU cluster, whose workers share the CPUs, `runs/gpu_cluster.py`.
- `sweep_memoryless_detection.py` — injected replays scored by both detectors; writes `paper/reported/inputs/detection/detection_sweep_summary.csv`.
- `sweep_memoryless_controls.py` — the detectors on activity that is not one clean replay; writes `detection_controls_summary.csv` beside it.

## `detector_comparison/` — the inventories compared (Part 1)
Step 3: it compares the event inventories of the detectors on the same recordings, reading the detection and decode outputs.
- `run_inventory_comparison.py` — compares the nine event inventories of each analyzed epoch on one substrate.
- `report_inventory_comparison.py` — the counts of one comparison run, per session and per animal: it reads the run and writes the report's tables and `report.md`; the tables are made by `analysis/detector_comparison/inventory_report.py` (what it uses beside them is `analysis/detector_comparison/report_inputs.py`).
- `run_event_features.py` — the features of every compared event of the nine inventories: the driver (epochs, workers, outputs, manifest); one epoch's tables are made by `analysis/detector_comparison/feature_epoch.py`.
- `add_state_shares.py` — adds each compared event's decoder-state shares to an event features run.
- `measure_exposure_in_well_visits.py` — each epoch's non-local detector exposure, rebuilt from an inventory comparison run's tables, and its part inside the well visits (the events summary's left-out rates).
- `sweep_memoryless_heldout.py` — held-out content of both detectors on simulated data; writes `detection_heldout_summary.csv` beside the sweep summaries.

## `event_evidence/` — are the events real (Part 2)
Step 4: it tests, with held-out spikes, whether the decoded events are real; its stored runs are read by the events summary and Figure 2.
- `run_state_evidence.py` — held-out spike evidence for each decoder state on every canonical HPC decode: the loop over the epochs, their reuse and the manifest; one epoch (its run, its settings, the reuse rule and the epochs listed) is `analysis/event_evidence/state_evidence/epoch.py`'s, the summary CSVs and the README's text `state_evidence/report.py`'s, the diagnostic figures `visualization/state_evidence_panels.py`'s.
- `summarize_state_calibration_in_visits.py` — the held-out state calibration re-summarized over the immobile windows that start inside a well visit, from the stored windows of `run_state_evidence.py` (Figure 2's supplement; nothing decoded again).
- `split_state_evidence_by_swr.py` — held-out spike evidence of Non-Local bouts, split by SWR coupling, over the bouts that start inside a well visit (it records the rules, `analysis_rules.analysis_rules`, and the bouts kept and left out in its provenance).
- `analyze_event_spike_evidence.py` — the spike-evidence test that non-SWR non-local events favor their decoded location: the driver (epochs, outputs); one epoch's events are scored by `analysis/event_evidence/spike_evidence_epoch.py` and its diagnostic figures drawn by `visualization/spike_evidence_figures.py`.
- `analyze_event_spike_evidence.py --all --jobs N` — the run of it the events summary reads, one process per epoch, N at once, into `event_spike_evidence/<epoch>/` with a `manifest.json` gathered from per-epoch records (run it in tmux; a stopped run is resumed by running it again). It scores every event; the summary reads the events that start inside a well visit and the quiet windows whose first sample is inside one.
- `score_nonlocal_restriction.py` — per-bin held-out scores of four decoders that allow the non-local states never, only inside SWRs, always, or inside SWRs with the local states (outside SWRs only the local states), on every analyzed epoch: for each fold the place-field encodings are fit on the decode's training bins of the other folds (more than 1 s from the fold), the transitions and initial conditions by EM with the fold's bins missing, and the fold's bins are scored under that fit (GPU; needs `--gpus`). The driver; one epoch's scores, tables and record are `analysis/event_evidence/nonlocal_restriction_epoch.py`'s (`run_epoch`, with the stored run's check `stored_record`).
- `measure_event_participation.py` — tetrode participation and spike rate of every canonical non-local event against one Local-rest control window of its length inside one well visit of the same epoch (CPU; the held-out tetrode and window runs read its controls).
- `score_event_likelihood_advantage.py` — the decoder's stored spike likelihood at each canonical event's decoded positions against the animal's position, per spike of the participation run's count (CPU).
- `score_tetrode_holdout.py` — the held-out tetrode score of every canonical non-local event and its Local-rest control: each tetrode left out of the decoder in turn and scored under the other tetrodes' position distribution against local coding, with encodings held out in folds of whole trials balanced by destination well, and its extra scores (the 95 % HPD length, the shuffled-event reference, the rate and mark parts, the place information; GPU; needs `--gpus`).
- `measure_bin_facts.py` — each decode bin's spikes over every tetrode and whether it is inside a well visit (the visits from the session cache only, whose entries the run records), on every epoch of the restriction run (CPU; reads the lab's database, read only).
- `sum_nonlocal_restriction_windows.py` — those per-bin scores summed over each canonical non-local event and its Local-rest control, with each window's spike count and its sums over the bins outside SWRs (CPU; `--restriction-dir` reads another restriction run). The driver and the run's input checks; one epoch's window table and record are `analysis/event_evidence/restriction_windows.py`'s (`run_epoch`).
- `detect_heldout_events.py` — the non-local events detected by the canonical rule from the restriction run's held-out state probabilities (Figure 2k reads them), with the restriction scores summed over each, which held-out and canonical events share a bin, and each epoch's bins, spikes and scores by category, well visit and held-out event window; each epoch checks that the rule on the canonical decode's own probabilities gives its canonical labels (CPU; `--restriction-dir` reads another restriction run). The driver; one epoch's tables, checks and record are `analysis/event_evidence/heldout_events_epoch.py`'s (`run_epoch`).

## `event_properties/` — what the events are like (Part 2)
Step 4, beside the last: it measures what the events are like (power, speed, content along the track); its stored runs are read by the events summary and Figures 2 to 4.
Each is over the events that start inside a well visit and the time inside one
(`docs/figure-pipeline.md`, "The data subset of Figures 2 and 3"), and records
its record of the rules (`rules`, `analysis_rules.analysis_rules`) in its manifest; `measure_content_along_arms.py`,
`measure_content_place_rate.py` and the `measure` stage of
`measure_ripple_class_structure.py` measure every event, and their readers select.
- `measure_ripple_class_structure.py` — do SWR-coupled and non-SWR non-local events differ by kind or by degree of ripple power: the two stages, the reading of their inputs and the manifest; the tests, their simulations, the spot checks and the label agreement are `analysis/event_properties/class_or_continuum.py`'s, the diagnostic figures `visualization/class_structure_panels.py`'s.
- `measure_brain_state_reference.py`, `measure_event_gamma.py`, `measure_event_start_and_rest_theta.py` — each epoch's running and rest reference levels, each event's gamma power, start distance and rest theta.
- `measure_content_mass_along_arms.py` — each event's posterior mass at each place along the arms, the content of Figure 3's content along the arms (`analysis/event_properties/content_along_arms.py`), read by `analysis/event_properties/content_runs.py`.
- `measure_event_speed.py` — each event's speed along the track, from its MAP positions and from its Continuous-state position distributions (`analysis/event_properties/event_speed.py`).
- `sweep_event_rule.py` — each epoch's non-local events, and those with no SWR, at other settings of the event rule (the sensitivity check of Figure 2's supplement; the canonical events are not changed).
- `measure_nonlocal_by_signal.py` — each epoch's immobile time bins by ripple power, by MUA and by non-local probability (Figure 2i and the MUA panel of Figure 2's supplement).
- `measure_state_by_signal.py` — each epoch's immobile time bins inside the well visits by ripple power and by MUA and by decoder state class (Local, non-local or No-Spike probability above 0.8, or none; `Processed-Data/state_by_signal`), for the top strips of Figure 2i and of its supplement's MUA panel and the events summary's `*_share_at_detection_level` values.
- `measure_gamma_trigger_windows.py` — each epoch's windows of slow and fast gamma around the start of every immobile non-local event (by SWR overlap), made as `measure_trigger_windows.py` makes its windows, on the per-bin power `measure_event_gamma.py` stores (`Processed-Data/event_gamma_trigger_windows`), for the gamma traces of Figure 3's supplement (S3 i, j). Run after `measure_event_gamma.py`.
- `measure_trigger_windows.py` — each epoch's windows of ripple power, MUA, theta power and head speed around the start of every immobile non-local event (by SWR overlap) and of MUA around the start of every No-Spike period inside a well visit, one row per window and signal (`Processed-Data/event_trigger_windows`), for Figure 2g, its supplement's No-Spike and traces panels, and the frames' event counts Figure 2 checks the canonical table against.
- `measure_content_place_rate.py` — the rank, among the track's real places, of the saved encoding model's summed ground intensity at each event's decoded place: the events decoded where the tetrodes fire little (CPU; reads the event table and the detectors, no database).
- `bootstrap_event_properties.py` — bootstrap of the SWR against non-SWR property contrasts.

## `tables/` — the event and stop tables
Step 5: it builds the canonical event, arm, patch, sequence and stop tables from the decodes and the behavioral covariates; the model series read them.
- `prepare_replay_content_data.py` — build the canonical replay-content tables (event / event-arm / event-patch / event-sequence / stop).
- `assemble_replay_content_shards.py` — assemble per-animal table shards into one bundle.
- `write_regeneration_manifest.py` — validate candidate covariate bundles and write the release manifest.

## `behavior/` — what the animal did and what the behavioral model says
Step 5's input: it builds the behavioral covariate table the table builder joins to the stops.
- `build_qvals_table.py` — build the per-stop behavioral-model covariate table (`qvals_table`).

The Part 3 model runners are under `replay_models/`, one folder per subpackage of
`analysis/replay_models/`. Their scripts run the stages of the series' runner
(`analysis/replay_models/series_runner.py`, on `runs/series_pieces.py`). Each family registers itself from its analysis package
(`analysis/replay_models/rate/family.py`,
`analysis/replay_models/content/family.py`,
`analysis/replay_models/mpfc/family.py`); `analysis/replay_models/families/`
imports the three, so that every series script, which imports it, knows every family.
- `launch_series.py` — runs a run's stages in tmux, for every family (rate, content, mPFC), with a number of CPU workers (each pinned to its cores) or one worker per listed GPU; prints what it will run and starts only with `--go`.
- `verify_series_fits.py` — the verify step of a finished rate or content series run: every stored fit fully checked (`series_runner.verify_fits`: the support, the columns left out and the column sums, which a read does not compare), recorded per fit in `<run>/verified_fits.json`; exits with an error naming a fit that failed.

## `replay_models/rate/` — event rates ([../docs/rate_series.md](../docs/rate_series.md))
Step 6: the rate series, fitted on the canonical tables; Figures 4 and 6 and Supplementary Figures S4 and S5 read its stored fits (`pinned_runs.RATE_SERIES_RUN`).
- `check_visit_covariate_collinearity.py` — the collinearity gate of the rate series' covariates (value, uncertainty, the outcome, the ten earlier outcomes, the visit index, the trials since the rule change, the visits since the patch entry, the recording day) on the analyzed visits, per animal and for all, before any fit reads them; no event is read; writes `models_convention/checks/visit_covariate_gate_{terms,pairs}.parquet`.
- `fit_rate_series.py` — the rate series' runner: `plan` a run (its response, animals, kinds, models, units of the fit and settings), make each animal's cohort rows once (`cohort`), and fit each animal, kind and model at the animal and at the day (`fit`; a day holds the penalties of the animal fit of the same run); stores the fits whole under `models_rate_series/<run id>__response-<real | simulated-<scenario>-<seed>>/`. The response `simulated:<scenario>:<seed>` draws events on the real visits from a planted truth (`rate.simulation`); `real` is refused without `--allow-real-response`.
- `read_rate_series.py` — from the stored fits, without a new fit: the unit tables (`read`), the plain rates and the event rule's drop (`rates`), and the readings over animals and over days (`summarize`).
- `assess_rate_series.py` — the held-out comparison (`heldout`, `heldout_summary`; folds, blocks of visits and penalties are options) and the goodness-of-fit checks (`checks`, `checks_summary`) of a run's stored fits.
- `draw_condition_rasters.py` — working views for the lab, not paper figures: twelve pages of event rasters of a run's visits by condition (the reward, the expected reward, the session, a rule change, a move between patches, the well, the time after a past event), with the observed rates under them (`rate.condition_rasters`, `visualization/condition_raster_pages.py`); reads the run's cohorts (default the pinned run) and writes the pages, the tables they are drawn from and a manifest (the run's record of the rules, the visits on no row of each page, every file with its sha256) into `<run>/views/condition_rasters/` (`--output-dir` elsewhere); a stale run is refused unless `--draft`, which marks every page.

## `replay_models/content/` — the content series ([../docs/content_series.md](../docs/content_series.md))
Step 6: the content series, fitted on the canonical tables; Figures 5 and 6 and Supplementary Figure S5 read its stored fits (`pinned_runs.CONTENT_SERIES_RUN`).
- `fit_content_series.py`, `read_content_series.py`, `assess_content_series.py` — the content series' stages on the shared series runner (the family `content`); launched by `replay_models/launch_series.py`.
- `draw_content_maps.py` — the content maps, working views with nothing fitted, and the values Figure 5 draws: where the analyzed events' content lies on a common frame of the track, one page per comparison of Figure 5, the kinds in rows and time in columns, in two frames and two weightings, and animal by animal, led by a diagram of how the two frames place the arms (`frame_diagram`); writes `content_maps/` under the data root or `--output-dir` ([../docs/content_series.md](../docs/content_series.md), "The content maps"). Every page leaves out the events of the visits before an epoch's first patch switch (no patch just left); `events.parquet` and `content.npy` keep them. `--draft` reads a stale content-mass run.

## `replay_models/mpfc/` — the mPFC series ([../docs/mpfc_series.md](../docs/mpfc_series.md))
Step 6: the mPFC series, fitted on mPFC spikes and the canonical event tables; Figure 7 reads its stored fits (`pinned_runs.MPFC_SERIES_RUN`).
- `fit_mpfc_series.py` — the mPFC series' runner on the shared series runner (the family `mpfc`, whose stages are in `analysis/replay_models/mpfc/family.py` and `stages.py`): `plan` a run (its response, the recording days with cortical sorting among the analyzed epochs, the models of `MODELS` and `VARIANTS`, the cells: every cell, `--cells-per-day N` spread over their firing rates, or `--cells <nwb>:<ids>`), make each day's rows, cells, counts and event sets once (`cohort`; with `simulated:<scenario>:<seed>` the counts drawn on the real rows and the planted truth stored beside), and fit each day and model over the day's cells (`fit`; the search starts from the parent model's fit of the same day); stores under `models_mpfc_series/<run id>__response-<real | simulated-<scenario>-<seed>>/`. `real` is refused without `--allow-real-response`. Its stages are launched by `replay_models/launch_series.py`.
- `read_mpfc_series.py` — from the stored fits, without a new fit: each day's and model's per-cell readings (`read`) and the readings over cells, days and animals with each model beside its variants, and for a simulated run the readings joined to their truth (`summarize`).
- `assess_mpfc_series.py` — the held-out comparison per cell on blocks of visits (`heldout`, `heldout_summary`; folds, blocks, penalties and models are options) and the goodness-of-fit checks (`checks`, `checks_summary`) of a run's stored fits.
- `run_place_simulation.py` — a limited simulated run of the place models on one synthetic day (`validation.synthetic_days`; no real table is read), CPU only: the spike counts drawn by the series' simulation for each planted truth (no place effect, `place`, `place_only`), the place models fitted on the full base B6 with the series' own design, fit and readings, and the two place comparisons scored on held-out blocks of visits (`time`: one fit timed; `run`: the whole run under `--out-dir`). Run once on 2026-12-11 with the first design of Q-place ([../docs/mpfc_series.md](../docs/mpfc_series.md), "The place models").

## `figures/` — publication figures
The last step: each script draws one figure from stored outputs and the committed summaries, never fitting a model.
- `generate_figure01.py` — Figure 1, the switching state-space model: its states, how each scores spikes and how position moves, shown on a simulated run (reads no lab data; writes `paper/figures/figure01/`).
- `generate_figure02.py` — Figure 2, the non-local events against SWRs on the recordings: the decode of the example session, examples, overlap with SWRs, and the stored event and signal tables (writes `paper/figures/figure02/`). `--draft` renders a marked draft from the event inputs made before the table rebuild; without it the figure refuses those inputs.
- `generate_figure07.py` — Figure 7, mPFC units around SWR and No SWR events, from the stored tables of the mPFC series run `pinned_runs.MPFC_SERIES_RUN` (nothing is fitted; writes `paper/figures/figure07/`).
- `generate_all_figures.py` — runs Figures 1 to 7 in turn, each in its own subprocess (`--skip`, `--only`); with `--include-supp` (`make figures-all`) it then runs `generate_supp_figure01.py` to `generate_supp_figure05.py`, and it does not run the other supplementary scripts below.
- `generate_figure03.py` — what a single SWR or no-SWR event is: its form (duration, spatial extent, speed, state probability) and where its content lies on the track (the track once per kind, content along the arms, and the distance of the content from the animal). `--draft` renders a marked draft from the event inputs made before the table rebuild (the register's analyzed epochs only).
- `generate_figure04.py` — when SWR and no-SWR events occur over a well visit (the observed rate, reward in the data and in the rate series' model), and the held-out gains of the terms its text tests; `--rate-run-dir` and `--rates-dir` name another rate series run. It reads no per-epoch event input and has no `--draft`.
- `generate_figure05.py` — how the content changes over a visit and with experience: a strip of content maps over a visit and after a patch switch (read from `content_maps/`, `draw_content_maps.py`), the content series' shares by class of arm over a visit, its model's odds, the arms visited recently, reward, and the held-out gains of the terms its text tests.
- `generate_figure06.py` — from one event to the next, around the four pairings of kinds (the earlier event's kind by the later one's): two example visits, each a run of successive events with their decoded positions and content on the track, the rate after a past event and the kind of the next event (the rate series), and the overlap with the previous event of each kind and the arms the previous event represented (the content series), and the held-out gains of those terms in both series.
- `generate_supp_figure04.py` — the rate series' supplement (S4): the rate models' covariates, their other effects and the variants' held-out gains; the event rasters (second page); the leaving curve, the reward on earlier visits, the drift over the session and the terms' held-out gains (third page).
- `generate_supp_figure05.py` — the content series' supplement (S5): the content models' outcome and covariates (first page); their other curves, checks and held-out gains (second page); the model's curves over the visit, the recency curve, reward in the data by class of arm, the held-out gains and value (third page).
- `generate_supp_figure01.py` — supplemental figure: the Widloski & Foster detector against the state-space detector in simulation.
- `generate_supp_figure03.py` — Figure 3's supplement (S3): example events of each kind, how fast their position distribution moves, where their content is and how many wells and patches it spans, and slow and fast gamma around event starts; reads the canonical event table and the stored event-speed, content and gamma-window runs (writes `paper/figures/supp_figure03/`). `--draft` as Figure 3's.
- `generate_supp_literature_table.py` — Supplementary Table S1: reads `paper/tables/table_s1_literature_parameters.csv` and writes `paper/tables/table_s1_literature.tex`, which `paper/main.tex` inputs; needs no lab data.
- `generate_supp_figure02.py` — Figure 2's supplement (S2), fourteen panels in six rows: the decoder's states calibrated by held-out spikes, MUA in No-Spike and the time in each state, moving and still; the event rule's sensitivity and the timing table; non-local time against MUA, the HPD coverage, the held-out tetrode gain split by bins with and without spikes, and tetrode participation; the step test at the SWR threshold and the gain outside SWRs away from the SWRs; Figure 2g's traces per animal and the distance of the content from the animal; the share of each detector's events that each other detector's events overlap (reads every analyzed epoch's decode frame; writes `paper/figures/supp_figure02/`, `--output-dir`; `--draft` as Figure 2's).

## `workflows/` — runners that run other scripts
A convenience over steps 1 to 5: it runs the table builders in dependency order.
- `run_refits.py` — rebuilds the canonical tables in dependency order (`make refits`; `--dry-run` lists the runs). The series are launched by `replay_models/launch_series.py`.

## `checks/` — parity, audits, checks and doc writers
Not on the path to a figure: it checks and audits the other steps and writes the generated documents.

The mgcv comparisons (`compare_regression_to_mgcv.py`, `compare_interleaved_to_bam.py`,
`compare_mpfc_series_to_mgcv.py`) run R through `find_rscript()`
(`analysis/regression/validation/mgcv_data_sets.py`): the `Rscript` named by
`$CSR_MGCV_RSCRIPT`, else the `Rscript` on `PATH`; `--rscript` overrides both. Each run
records the R and mgcv versions in its output, as `r_version` and `mgcv_version`. The
committed fixtures were made with `"R version 4.5.3 (2026-03-11)"` and mgcv `"1.9.4"`
(for example `tests/analysis/regression/data/mgcv/poisson_one_smooth.json`; the `bam_*.json`
files there and `tests/analysis/replay_models/mpfc/data/mgcv/mgcv_fits.json` record the same).

- `check_data_availability.py` — tries to load each data component (position, spikes, LFP, events) of every session and epoch from the lab's database (read only) and writes which succeed to a CSV (`--output`, default `data_availability.csv` beside the script; `--animal`).
- `compare_memoryless_to_reference.py` — the memoryless port beside an independent re-implementation of the Widloski & Foster reference's sorted-cell arithmetic (`analysis/detection/memoryless_sequence/validation/matlab_reference.py`); writes `paper/reported/inputs/detection/reference_check_summary.csv`.
- `check_fit_provenance.py` — which fitted artifacts under `models*/` are stale for the tables they read.
- `american_spelling.py` — finds British spellings in the repository's tracked text (code names included) and reports them with the American spelling; `--fix` rewrites them in place; `tests/repository/test_american_spelling.py` runs the report.
- `mutation_check.py` — AST mutation check on the covariate builders (`docs/design/builder_test_floor.md`).
- `compare_regression_to_mgcv.py` (with `compare_regression_to_mgcv.R`) — the shared regression fitter beside mgcv on four synthetic data sets (the fit and the agreement are `regression/validation/gam_comparison.py`'s); rewrites the fixtures in `tests/analysis/regression/data/mgcv/` ([../docs/design/regression_fitter.md](../docs/design/regression_fitter.md)).
- `compare_interleaved_to_bam.py` (with `compare_interleaved_to_bam.R`) — the responses fitter's interleaved search alone, on one response, beside mgcv's `bam(method = "fREML")` on two synthetic data sets (`discrete = FALSE` and, where the data are not rounded, `discrete = TRUE`; the fit and the agreement are `regression/validation/bam_comparison.py`'s); rewrites the `bam_*.json` fixtures in `tests/analysis/regression/data/mgcv/` ([../docs/design/regression_fitter.md](../docs/design/regression_fitter.md)).
- `compare_mpfc_series_to_mgcv.py` (with `compare_mpfc_series_to_mgcv.R`; the computation is `analysis/replay_models/mpfc/validation/mgcv_comparison.py`) — the mPFC series' cell models (the two kernels, the own history, the full base) beside mgcv on one synthetic day: at fixed penalties, each cell's REML alone, and mgcv's summed REML score on lines through the pooled choice; rewrites the fixture in `tests/analysis/replay_models/mpfc/data/mgcv/` ([../docs/mpfc_series.md](../docs/mpfc_series.md)).
- `compare_regression_to_neurospatial.py` — run with neurospatial's own interpreter: its REML penalty selection on one synthetic term, written to `tests/analysis/regression/data/neurospatial/`.
- `simulate_interval_coverage.py` — the coverage of the animal-balanced interval when the draws resample animals then sessions (the convention's rule), animals then days then sessions, or animals only, in simulation (`analysis/validation/interval_coverage.py`); writes the table to `--out` (`--quick` for a smoke run).
- `check_stored_folds_reproduce.py` — reads only: the held-out runs' stored folds are the fold rule's (`analysis/regression/folds.py`) from the session cache's trials, with the counts their manifests record, and the held-out tetrode run records the same fold counts as the restriction run; exits non-zero on any difference (`--workers`, `--epochs`).
- `time_regression_fitter.py` — wall time and peak memory of the shared regression fitter on fixed synthetic workloads (one session per family, 30 sessions, the calibration, a penalty selection, its tests), the first call apart from the rest, each case in its own pinned process, with the load average.
- `write_regression_reference.py` — writes the outputs of the shared regression fitter's reference cases (`analysis/regression/validation/reference_cases.py`: seeded inputs, one public entry each, and the rule that compares outputs with their references) to `tests/analysis/regression/data/numpy_reference/`, the fixtures `tests/analysis/regression/test_reference_fixtures.py` compares the fitter with.
- `write_pipeline_map.py` — regenerates `docs/regression_pipeline_map.md`; `--check` fails on drift.
- `write_epoch_register_doc.py` — rewrites the generated parts of `docs/epoch_register.md`; `--check` fails on drift.

### Developer checks (not on the path to a figure)
- `audit_stop_table_reward_history.py` — a keyed-parity audit of a candidate stop table against its reference.
- `freeze_regression_baseline.py`, `compare_to_golden_baseline.py` — freeze a golden baseline of the canonical tables, and diff a regenerated root against it.
- `table_parity.py` — rebuild every canonical table into a scratch root, and diff two roots table by table.
- `compare_regression_reference.py` — reads only: fits a real slice (three sessions, one each of chimi, j16 and wilbur; a rate and a content model at fixed log penalties) with the shared regression fitter, and writes the fits to a folder (`--write`) or compares them with a folder's by the reference rule (`--against`).
- `diagnose_trial_detection.py` — two diagnostic figures, one session's track-segment trace with the detected trip starts and ends and, over all events, which arm each predictor marks; writes `trial_detection_sanity` and `predictor_collapse` (`.png`, `.pdf`) to `--output-dir` (default `paper/figures/qc_diagnosis`; `--animal`, `--day`, `--epoch`).

## `reported/` — the reported values
The step that turns stored outputs into the paper's numbers: it builds the summaries, then the LaTeX macros.

Every number the project reports is read from a summary file, named for what it holds
(`paper/reported/<summary>.json`: survey, detection, events, behavior, mpfc).
- `summarize.py --summary NAME` — writes that summary from outputs the analyses already wrote
  (`continuum_swr_replay.reported.<name>`), with a record of the code that built it; refits nothing.
  It writes into `paper/reported/` only from committed code; `--output-dir` makes a trial build.
- `check_release.py` — before a milestone: fails on a summary that is missing, stale or mis-tagged,
  or on a pending value the manuscript cites (`make release-check`).
- `emit_reported_values.py` — writes `paper/reported_values.tex` (one LaTeX macro per value) and rewrites the
  number inside every `<!--v:<summary>.key-->…<!--/v-->` marker in the markdown under `paper/` and `docs/`
  (markers in code are left alone). Every number it changes is listed in `paper/reported/changes.md`.

## Moved scripts

Where each moved script went (2026-10 and 2026-11) is recorded in
[../docs/history/2026-module-moves.md](../docs/history/2026-module-moves.md).
