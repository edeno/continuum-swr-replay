# Documentation index

Every documentation artifact has **one home by type**. This index states the scheme so
it stops drifting; add new docs to the matching home.

## Where each doc TYPE lives

| type | home | what it is |
|---|---|---|
| catalog | `docs/rate_series.md` | the rate series' models: base, question and joint layers (mirrors `rate.models.MODELS`) |
| catalog | `docs/content_series.md` | the content series' models, in the rate series' form: the form, the code, the validation, goodness of fit (the table is `content/models.py`'s `MODELS`) |
| catalog | `docs/mpfc_series.md` | the mPFC series' models (one per cell and recording day), in the rate series' form (mirrors `mpfc.models.MODELS`) |
| definitions | `docs/covariate_dictionary.md`, `docs/behavior_model_covariates.md` | canonical covariate definitions; the `qvals_table` data dictionary |
| reference (models) | `docs/behavior_models.md` | the SpatialBanditTask generative models (Beta-Bernoulli, HMM, Q-learners) that produce the behavioral covariates |
| results | `paper/reported/questions.md` (generated) | every reported value, under the question it answers, in the paper's outline |
| reference | `docs/task_description.md`, `docs/cached_trials_for_testing.md`, `docs/known_issues/` | task/data background |
| cohort | `docs/epoch_register.md` | which run epochs are analyzed, and the reason for every other one (mirrors `data_loaders/epoch_register.py`) |
| **design spec** (scientific/methodological) | **`docs/design/`** | analysis designs — human-discoverable for collaborators/reviewers |
| history | `docs/history/` | where moved code and data went, the dated reference comparison and its audit, the values removed from the docs on 2026-10-26, and the dated audits the docs once cited (no longer in the repository); not current instruction |
| implementation plan (agent process) | `.claude/docs/plans/` | working plans not yet carried out (no plan is tracked: the last, `replay_detection_comparison/`, was removed and its open phases are in `TODO.md`; the assistant's skill files in `.claude/skills/` are not in the repository) |
| code map (generated) | `docs/regression_pipeline_map.md` | every pipeline module with the public names it defines, grouped by stage; generated, and it gives no run order (the path from the data to the figures is [reproduce.md](reproduce.md)) |
| model tables (code) | `rate.models.MODELS`, `content.models.MODELS` (`src/continuum_swr_replay/analysis/replay_models/`) | the rate and the content series' models, each mirrored in its doc |

Rule of thumb: **published/scientific → `docs/`; agent-process → `.claude/`.**

## Terms

- **Part 1 to Part 4**: the parts of the paper's outline (`SECTIONS` in
  `src/continuum_swr_replay/reported/questions.py`): Part 1 the model, Part 2 the events (it works, it finds events
  other methods do not, the events are real, what they are like), Part 3 the events and behavior, Part 4 the events and
  the mPFC. Part 0 is the introduction's survey of published replay studies.
- **Series**: a set of regression models fitted together to answer a chain of questions: the rate series, the content
  series and the mPFC series (the tables `rate.models.MODELS`, `content.models.MODELS`, `mpfc.models.MODELS`).
- **Family**: one series' entry in the runner's `FAMILIES` (`rate`, `content`, `mpfc`; `analysis/replay_models/series_runner.py`),
  which sets what differs between series runs; the stages are shared.
- **Unit of the fit**: what one fit covers: a session, a recording day or an animal
  (`analysis/regression/units.py`; `docs/design/2026-11-24-unit-of-fit.md`).
- **Inventory**: one detector's list of events over the analyzed epochs, one row per event
  (`analysis/detector_comparison/schema.py`).
- **Rule R-T**: per epoch, keep the CA1 tetrodes whose ripple envelope couples to the other tetrodes; the SWR detectors
  read only those (`analysis/detection/ripple_tetrodes.py`).
- **"tables"** names three things: `src/continuum_swr_replay/tables/` (the schema, row ids and file format of canonical
  tables), `analysis/event_tables/` (the code that builds the event, arm, patch and stop tables) and `scripts/tables/`
  (the scripts that run that build).

## `docs/` contents

- [../paper/reported/questions.md](../paper/reported/questions.md) — *start here*: every question of
  the paper, by part, with the values that answer it (generated from
  `src/continuum_swr_replay/reported/questions.py` and the summaries).
- [reproduce.md](reproduce.md) — *how to run*: each level of rebuild, the full rebuild in order, the decoders.
- [figure-pipeline.md](figure-pipeline.md) — *figures*: each figure's script, inputs, output and tests.
- [data-lineage.md](data-lineage.md) — *data*: what each stage reads and writes, from the NWB files to the summaries.
- [development.md](development.md) — *development guide*: the rules for working here (`CLAUDE.md` imports it).
- [rate_series.md](rate_series.md) — *catalog*: the rate series' table of models, in three layers.
- [content_series.md](content_series.md) — *catalog*: the content series, in the rate series' form.
- [mpfc_series.md](mpfc_series.md) — *catalog*: the mPFC series, one model per cell and recording day.
- [covariate_dictionary.md](covariate_dictionary.md) — *definitions*: the meaning of each covariate of the canonical tables.
- [behavior_model_covariates.md](behavior_model_covariates.md) — *definitions*: the `qvals_table.parquet` data dictionary.
- [behavior_models.md](behavior_models.md) — *reference*: the generative behavioral models behind those columns.
- [task_description.md](task_description.md) — *reference*: the behavioral task and recording setup.
- [epoch_register.md](epoch_register.md) — *cohort*: the exclusion rule, its reasons, and every excluded or pending epoch.
- [cached_trials_for_testing.md](cached_trials_for_testing.md) — *reference*: the test-fixture trial cache.
- [regression_pipeline_map.md](regression_pipeline_map.md) — *code map* (generated by `scripts/checks/write_pipeline_map.py`): every module with its public names, no run order; the path is [reproduce.md](reproduce.md).
- [design/](design/) — *design specs*. The line under each spec's title gives its status: implemented, superseded by another doc, a proposal (not implemented), or a historical record.
  - [builder_test_floor.md](design/builder_test_floor.md) — the measured value-level test coverage of the covariate builders.
  - [2026-05-27-figure01-revision-design.md](design/2026-05-27-figure01-revision-design.md) — the Figure 1 revision.
  - [2026-06-23-replay-trajectory-metrics-design.md](design/2026-06-23-replay-trajectory-metrics-design.md) — per-event trajectory metrics (not implemented).
  - [2026-06-25-non-swr-event-reality-design.md](design/2026-06-25-non-swr-event-reality-design.md) — the spike-evidence test that non-SWR events are real.
  - [2026-06-27-state-space-point-process-event-model.md](design/2026-06-27-state-space-point-process-event-model.md) — a state-space point-process model of event onsets (not implemented).
  - [2026-08-21-covariate-naming-scheme.md](design/2026-08-21-covariate-naming-scheme.md) — proposed predictor-column names.
  - [2026-10-03-full-pipeline-refresh-design.md](design/2026-10-03-full-pipeline-refresh-design.md) — the October re-decode and regeneration (done 2026-10-12).
  - [2026-10-04-decoder-transition-prior.md](design/2026-10-04-decoder-transition-prior.md) — the decoders' discrete-transition prior.
  - [2026-10-09-swr-source.md](design/2026-10-09-swr-source.md) — the paper's one SWR source and the interface its consumers read.
  - [2026-10-09-artifact-detection.md](design/2026-10-09-artifact-detection.md) — the LFP and spike artifact detector and its one mask.
  - [2026-10-09-swr-tetrode-selection.md](design/2026-10-09-swr-tetrode-selection.md) — rule R-T, the CA1 tetrodes the SWR detectors read.
  - [2026-11-10-questions-and-numbers-design.md](design/2026-11-10-questions-and-numbers-design.md) — one question list with each question's numbers.
  - [2026-11-12-paper-question-outline.md](design/2026-11-12-paper-question-outline.md) — proposed questions and subquestions of the paper.
  - [2026-11-24-unit-of-fit.md](design/2026-11-24-unit-of-fit.md) — the unit of the fit of the behavior models: one fit for each recording day and for each animal, a baseline for each session (design C), with the lead's decision and the simulation evidence.
  - [2026-12-05-joint-models-of-replay-and-leaving.md](design/2026-12-05-joint-models-of-replay-and-leaving.md) — a shared-frailty model of replay and leaving, a latent-state model of rate, content, leaving and choice, and models of the sequence of events' content (proposed, not implemented).
  - [2026-12-06-stored-fits-without-pickles.md](design/2026-12-06-stored-fits-without-pickles.md) — the model series' cohorts and fits stored as parquet, netCDF and JSON in place of pickles, each design rebuilt and checked at reading (design approved on 2026-12-06; the rate and content series' part implemented, the mPFC series' not).
  - [regression_fitter.md](design/regression_fitter.md) — the shared regression fitter: its likelihoods, convergence and penalty rules, its cost, and its agreement with mgcv, neurospatial and the current fitters.
  - [replay_detection_comparison/](design/replay_detection_comparison/) — published detectors run on the same recordings; start at [overview.md](design/replay_detection_comparison/overview.md).
    - [01](design/replay_detection_comparison/01-yu-swr-detector.md) Yu SWR detector;
      [02](design/replay_detection_comparison/02-memoryless-sequence.md) Widloski & Foster sequence detector;
      [03](design/replay_detection_comparison/03-inventory-comparison.md) inventory comparison;
      [04](design/replay_detection_comparison/04-event-features.md) event features;
      [05](design/replay_detection_comparison/05-validation.md) validation (parked).
    - [memoryless_simulation_controls.md](design/replay_detection_comparison/memoryless_simulation_controls.md),
      `docs/design/replay_detection_comparison/detector_comparison.md` (removed 2026-12-06; in the git history before `1d16805e4`),
      [literature_parameter_corrections.md](design/replay_detection_comparison/literature_parameter_corrections.md);
      the survey [../paper/tables/table_s1_literature_parameters.csv](../paper/tables/table_s1_literature_parameters.csv);
      vendored source [reference/widloski_foster_2025/](../reference/widloski_foster_2025/),
      [reference/yu_2017_franklab/](../reference/yu_2017_franklab/).
- [known_issues/](known_issues/) — *reference*: documented data and pipeline issues.
  - [reported_statistics_choices.md](known_issues/reported_statistics_choices.md) — *open*: undecided choices of the reported statistics.
  - [2026-10-12-full-redecode-r11.md](known_issues/2026-10-12-full-redecode-r11.md) — the October re-decode: what changed and what stays stale.
  - [wilbur20210404_missing_ca1_ripples.md](known_issues/wilbur20210404_missing_ca1_ripples.md) — a depletion session with no CA1 ripples.
  - [current_arm_trunk_fallback.md](known_issues/current_arm_trunk_fallback.md) — the destination fallback (fixed; regeneration pending).
  - [contains_path_length_confound.md](known_issues/contains_path_length_confound.md) — `contains_path_to_next` depends on trip length.
  - [nonlocal_minimum_duration_rounding.md](known_issues/nonlocal_minimum_duration_rounding.md) — the 15 ms minimum of the non-local and MUA events was 7 samples; fixed 2026-11-30 (8 samples).
  - [smooth_by_a_thin_level.md](known_issues/smooth_by_a_thin_level.md) — *open*: a smooth by a level has no support count.
  - [penalized_level_split_by_its_prior.md](known_issues/penalized_level_split_by_its_prior.md) — *open*: with a baseline intercept per session, a penalized level a session holds alone is split by its prior.
  - [calibration_stops_at_a_failed_fit.md](known_issues/calibration_stops_at_a_failed_fit.md) — *open*: a declared-penalty calibration stops when one unit's first fit fails at a trial penalty.
  - [block_count_repeated_contingency.md](known_issues/block_count_repeated_contingency.md) — *open*: `trials_since_block_change` continues an old count when a contingency label repeats.
  - [pump_before_poke_chimi20200218_06_r3.md](known_issues/pump_before_poke_chimi20200218_06_r3.md) — *open*: a 0.8 ms pump pulse 3.5 s before a poke; the visit stays an omission.
- [history/2026-module-moves.md](history/2026-module-moves.md) — *history*: where moved code and data went in 2026, and the dated audits the docs once cited.
- [history/reference_comparison_2026-09-17.md](history/reference_comparison_2026-09-17.md) — *dated audit*: the project's findings compared with eight published papers; the PDFs it cites are not in the repository.
- [history/reference_audit_2026-09-17.md](history/reference_audit_2026-09-17.md) — *dated audit*: the check of those eight references; it cites the same PDFs, which are not in the repository.
- [history/2026-12-06-series-decision-records.md](history/2026-12-06-series-decision-records.md) — *history*: the decision tables of the rate, content and mPFC series (rows D, C and M), moved from the removed regression-convention plan.
- [history/2026-10-26-removed-reported-values-part1.md](history/2026-10-26-removed-reported-values-part1.md) to [part4](history/2026-10-26-removed-reported-values-part4.md) — *history*: the analyses and numbers taken out of the docs, for Parts 1 to 4, when their typed numbers became reported values (2026-10-26).

## Code layout

`src/continuum_swr_replay/` is layered, and the stages below are listed in the order the
data flows; `docs/development.md` ("Project Structure") lists the same packages in the
same order. Code may import from its own layer and the layers below it, never from a
layer above:

1. **Foundation** (imported by every stage): `paths.py`, `pinned_runs.py`, `parameters.py`, `data_types.py`,
   `intervals.py`, `columns.py` (`require_columns`), `session_cache.py` (the behavioral session
   cache: where it is, reading an entry, the record of what a run read),
   `tables/` (canonical tables: schema, row ids, parquet I/O), `runs/` (provenance, CLI, batch
   loops, and `stored_pieces.py`, the standard JSON,
   the header and parts and the netCDF arrays of any stored piece, which the series' stores share) and the first two stages, `data_loaders/` and `decoding/`. A foundation module imports
   only other foundation modules. In `analysis/`, `constants.py` imports only the foundation;
   `shared_statistics.py` holds the statistics that know nothing of the task
   (the signed-rank test, the animal-balanced
   summary over sessions, the nested bootstrap) and imports nothing from the package;
   `regression/` is the shared fitter (arrays in, fits out; its modules, from the term specifications
   (`terms.py`), the design they build (`design.py`), the REML score (`reml.py`) and the search over
   penalties (`penalty_search.py`) to the fitting loop, are listed in
   [design/regression_fitter.md](design/regression_fitter.md)), which knows nothing of the task and
   which any `analysis/` package may import; `regression/validation/` and
   `detection/memoryless_sequence/validation/` hold the modules that only check results (the fitter's
   reference cases, its mgcv data sets and its fits compared with mgcv's `gam` and `bam`, the memoryless detector's re-implementation of the published
   one; `replay_models/rate/validation/` and `replay_models/mpfc/validation/` are the same for the rate
   series' validation measures and the mPFC series' synthetic days, and `analysis/validation/` for the
   coverage of the shared statistics' interval and of the across-session band in simulation): nothing outside a `validation` subpackage imports them, the scripts under `scripts/checks/`
   and the tests do; `literature_survey.py` computes the
   replay-study survey's numbers and needs no lab data.
2. **`analysis/`**: one package per question, in the order below. In Part 1 and Part 2 each imports only the
   packages before it, and `detector_comparison` and `event_properties` (same rank) do not import
   each other; none of them imports `behavior/`, `event_tables/` or `replay_models/`.
   `behavior/` → `event_tables/` → `replay_models/` import in that order. No `analysis/` code
   imports `visualization/` or `reported/`.
3. **`visualization/`** and **`reported/`** (the summary builders), side by side, then
   **`scripts/`** on top. `reported/` imports only the foundation and `analysis/` (it
   names and describes the statistics that `analysis/` computes). The readers of
   stored outputs and their checks are not builders: they live in the foundation
   (`paths.EventsInputs`, `runs/staleness.py`, `runs/io.py`) or beside the analysis that
   owns the output (`analysis/event_evidence/heldout_runs.py`,
   `analysis/event_properties/content_runs.py`,
   `analysis/detector_comparison/example_session.py`,
   `analysis/event_properties/epoch_measurements.py`; the staleness composition
   `output_staleness` in `analysis/event_definition/cohort_selection.py`), so the figures
   read them without the builders (`tests/repository/test_readers_outside_reported.py`).
   Nothing in `src/` imports `scripts/`.

There are no package cycles, and no module cycles either, inside a package
included (an import under `if TYPE_CHECKING:` does not run and does not
count). `tests/repository/test_import_layering.py` enforces every
rule above, and keeps `data_loaders/` from importing `analysis/`. It has no
allowlist: any violation fails.

| Stage | Package | Reads | Makes | Scripts |
|---|---|---|---|---|
| Load | `data_loaders/` | the lab's Spyglass database (read only) and the NWB files | one epoch's position, spikes, LFP, task events and trials; the epoch register of analyzed epochs | read by every script |
| Decode | `decoding/` | the loaded epoch | decode configs, the saved decode (`results.nc`) and its reader | `scripts/decoding/` |
| Rule | `analysis/event_definition/` | a decode, the SWR inventory, the artifact mask | analyzed and excluded time, immobility, the non-local event rule, the canonical SWR source, the decode masks, the classified event table and the well-visit selection (`cohort_selection.py`) | none of its own |
| Check | `analysis/decode_quality/` | a saved decode | whether the decode is trustworthy: decoding error, state fractions, calibration, raw-data flags, posterior summaries | `scripts/decoding/measure_decoder_quality.py` |
| Find | `analysis/detection/` | the recordings and decodes | the inventories: the SWR and Carey detectors and their per-epoch runs (`swr_epoch.py`, `carey_epoch.py`), rule R-T, the artifact detector, the memoryless sequence detector, its run on a recorded epoch (`memoryless_sequence/recorded_epoch.py`) and a run's settings (`memoryless_sequence/run_settings.py`), what Supplementary Figure S1 commits to (`memoryless_sequence/comparison_claims.py`), the paper's non-local detector applied to a decode (`nonlocal_events.py`), an epoch's decode frame as a decode makes it (`decode_frame.py`) and the frame remake from the stored decodes with its check (`frame_remake.py`), the simulated run Figure 1 shows it on (`simulated_run.py`) | `scripts/detection/` |
| Check | `analysis/event_evidence/` | the decode and the events | whether the events are real: held-out spike evidence per event and per decoder state (one epoch of the state-evidence run, `state_evidence/epoch.py`; its report, `state_evidence/report.py`) | `scripts/event_evidence/` |
| Compare | `analysis/detector_comparison/` | the inventories | the inventories on one schema and compared on the same recordings: overlap, exposure, counts, event features, held-out evidence, and the inventory comparison report's tables (`inventory_report.py`) | `scripts/detector_comparison/` |
| Describe | `analysis/event_properties/` | the events and the signals around them | what the events are like and how SWR and non-SWR events differ: event statistics, the property contrasts, class or continuum, gamma, theta, brain-state references, content occupancy | `scripts/event_properties/` |
| Task | `analysis/behavior/` | the stored behavioral-model values (the `qvals_table`) | what the animal did and what the behavioral model says: covariates, an epoch's well-visit intervals from the session cache (`covariates/visit_intervals.py`), design constants, track lookups | `scripts/behavior/` |
| Join | `analysis/event_tables/` | events, behavior and the decode | the canonical event, arm, patch and stop tables and their contracts | `scripts/tables/` |
| Model | `analysis/replay_models/` | the tables | the Part 3 rate and content series, the Part 4 mPFC series (`mpfc/`), the form, readings and held-out comparison they share, their runner (`series_runner.py`) and the run reader (`series_run_reader.py`, which the figures and the summary builders read a run through) | `scripts/replay_models/{rate,content,mpfc}/` |
| Report | `reported/` | the stored outputs | the summaries `paper/reported/<summary>.json`, the question list, the macros | `scripts/reported/` |
| Draw | `visualization/` | the stored outputs | the figures' panels and style; the readers of a figure's inputs that take its draft reading (`draft_inputs.py`; the event figures' in `events_figure_inputs.py`) | `scripts/figures/` |

`scripts/workflows/` and `scripts/checks/` run across stages. The run's bookkeeping that needs no
model is in `runs/series_pieces.py`, not in `replay_models/`.

| Paper part | Packages | Scripts | Summary |
|---|---|---|---|
| Part 1, the model | `detection`, `detector_comparison` | `scripts/detection/`, `scripts/detector_comparison/` | `paper/reported/detection.json` |
| Part 2, events | `decode_quality`, `event_evidence`, `event_properties` | `scripts/decoding/` (decoder quality), `scripts/event_evidence/`, `scripts/event_properties/` | `paper/reported/events.json` |
| Part 3, behavior | `behavior`, `event_tables`, `replay_models` | `scripts/behavior/`, `scripts/tables/`, `scripts/replay_models/` | `paper/reported/behavior.json` |
| Part 4, mPFC | `replay_models` (`mpfc/`) | `scripts/replay_models/mpfc/` | `paper/reported/mpfc.json` |

The summary names follow the paper's parts, not the package names: `reported/events/`
builds Part 2's summary from three packages, and `reported/detection.py` Part 1's from
two.

Inside `behavior/`, the top-level modules do not import `covariates/`; inside
`replay_models/`, `rate/`, `content/` and `mpfc/` do not import each
other, and the top-level modules (`series_form.py`, `series_readings.py`, `observed_cells.py`,
`series_comparison.py`, `series_run_reader.py`, `series_runner.py`, `series_io.py` (the
store of the rate and content series' cohorts and fits, without pickles), `visit_design.py`, `visit_cohort.py` (the cohort step the three
series share), `content_cohort.py` (the content series' cohort step, whose rows the mPFC series reads too), `visit_tables.py` (their input tables), `content_rates.py` (the observed rate of content by place, from the rate and the content series' observed tables, which it is given), `stored_designs.py` (a stored fit's designs built again and checked, for the rate and content series), the covariate and timing modules)
import none of them: a family registers itself in
the runner's `FAMILIES` (the rate series from `rate/family.py`, the content
series from `content/family.py`, the mPFC series from
`mpfc/family.py`). `families/` is the one place that imports all three, so
that a script that imports it knows every family; nothing in `src/` imports it. The layering
test checks these too. In `content/`, the table of models is `models.py` (the columns, the term
keys, the models), the rows, the unit step and the design `design.py`, the fit `fit.py`, the read
stage's tables of one fit `readings.py`, the family's runner entry `family.py`, then
`summaries.py` (the readings over units and animals), `comparison.py`, `checks.py`, `simulation.py` and `noise.py`; each imports only those before it in
the order `models`, `design`, `fit`, `readings`.

Inside a series' folder a file name says its role: `models.py` (the columns, the term keys and
the table of models), `fit.py`, `readings.py` (what is read from one fit), `summaries.py` (the
readings over units and animals), `family.py` (the family's entry for the runner), `comparison.py`
(the held-out comparison), `checks.py`, `simulation.py` and `io.py`; a module imports only the ones
before it in the order models, design, fit, readings. In `rate/`, `fit.py` also holds the family of
a fit and the counts along each curve's axis that each record keeps (`RATE_FAMILY` holds them, and
the fit reads it).

Where each moved, renamed or split module went (2026-10 and 2026-11) is recorded in
[history/2026-module-moves.md](history/2026-module-moves.md). The older behavior model families retired on 2026-12-05, what
each asked and what answers it now, are in
[history/2026-12-retired-model-families.md](history/2026-12-retired-model-families.md).

## Figure outputs

- **`paper/figures/<topic>/`** — publication figures only, in topic subdirs (main-text
  `figure0N/` and supplements `supp_figure0N/`). No loose files at the top level. Generated
  by `scripts/figures/generate_*.py`; each writes to its folder, `paper/figures/<name>/`,
  by the default of its `--output-dir`, and `--output-dir` writes elsewhere.

## Where results live

Three tiers:

1. **Result DATA** (`.parquet`/`.pkl`/`.nc`, gitignored) under the data root,
   `paths.processed_data_dir()` (`$CSR_PROCESSED_DATA_DIR` when set, else the checkout's
   `Processed-Data/`; the checkout is `paths.repository_root()`, see the development
   guide's convention 8). Code spells each location through `continuum_swr_replay.paths`
   (`replay_content_dir()`, `table_path(name, root)`), not
   inline. How the tables are stored and read is in
   [data-lineage.md](data-lineage.md).
   Which stored run of each analysis the paper reads is listed in
   `continuum_swr_replay.pinned_runs`.

   The canonical tables (events, event-arms, event-patches, sequences, stops) are built
   by `scripts/tables/prepare_replay_content_data.py`, and `qvals_table` by
   `scripts/behavior/build_qvals_table.py`, all at the root of `replay_content/`. The
   fits beside them:

   | dir | producer | holds |
   |---|---|---|
   | `models/`, `models_patch/`, `models_swr_{T,F}/`, `models_patch_swr_{T,F}/`, `models_dm/`, `models_swr_contrast/`, `models_leaf_*/`, `models_per_bin_rate/`, `models_per_event_swr_power/`, `models_convention/descriptive/`, `content_estimator_comparison/`, `event_source_comparison/`, `uncertainty_content/`, `stop_replay_summary.pkl`, `stage5b_*.pkl`, `stage6_*.pkl` | the runners of the retired model families ([history/2026-12-retired-model-families.md](history/2026-12-retired-model-families.md)) | their outputs, kept on disk and read by nothing supported |
   | `models_convention/checks/` | `scripts/replay_models/rate/check_visit_covariate_collinearity.py` | the collinearity gate of the rate series' covariates on the analyzed visits, per animal and for all, the product of the outcome and the value in the model's form and raw (`visit_covariate_gate_terms.parquet`, `visit_covariate_gate_pairs.parquet`, each with its `.provenance.json`); no event is read |
   | `models_rate_series/<run id>__response-<real \| simulated-<scenario>-<seed>>/` | `scripts/replay_models/rate/fit_rate_series.py`, `read_rate_series.py`, `assess_rate_series.py` | one run of the rate series ([rate_series.md](rate_series.md#how-to-run)): `run.json` (the plan), `cohorts/` (each cohort a header `<animal>__<kind>.cohort.json` with its parts: `.rows.parquet`, the kind model's `.design_rows.parquet`, `.rooms.parquet`, `.arrays.nc`), `fits/` (each fit a header `<stem>.fit.json` with its parts: `.units.parquet`, `.records.jsonl`, `.arrays.nc`; no pickle, `series_io.py`), `readings/` and `summaries/` (parquet), `heldout/<settings>/`, `checks/`, `pieces/` (each piece's status), `manifest.json`; every output with its `.provenance.json`, which names the response; `views/condition_rasters/`, the lab's working views of the run (`draw_condition_rasters.py`: pages, their tables and a manifest), read by nothing. A folder named `response-simulated-<scenario>-<seed>` holds events drawn from a planted truth on the real visits (its truth in `truth/`), not results |
   | `models_mpfc_series/<run id>__response-<response>/` | `scripts/replay_models/mpfc/fit_mpfc_series.py`, `read_mpfc_series.py`, `assess_mpfc_series.py` | one run of the mPFC series ([mpfc_series.md](mpfc_series.md#how-to-run)), in the rate series' run layout, its cohorts and fits still pickles (`<stem>.pkl`) |

   The series select the events and bins that start inside a well visit, no later
   than the cap on the time since its first poke-in (`cohort_selection.select_analyzed_events`,
   `analysis/constants.py:VISIT_TIME_CAP_S`; the rate bins after the cap are left out
   by `visit_cohort.cohort_rows`).

   The upstream runs:

   | location | `paths.` | producer | holds |
   |---|---|---|---|
   | `Processed-Data/` (root) | `processed_data_dir()` | `scripts/decoding/run_decoding_bandit.py` | the per-epoch decodes: `*_results.nc`, `*_detector.pkl`, `*_environment.pkl`, `*_data_over_time.pkl` (file names: `decoding/files.py:decode_paths`) |
   | `artifact_intervals/<run_id>/` | `artifact_intervals_root()` | `scripts/detection/run_artifact_detection.py` | the artifact intervals each epoch's excluded time is built from |
   | `replay_detection_comparison/swr/<run_id>/` | `swr_inventory_root()` | `scripts/detection/run_swr_detection.py` | the SWR inventories (Kay and the other detectors) |
   | `replay_detection_comparison/memoryless/<run_id>/` | `memoryless_root()` | `scripts/detection/run_memoryless_detection.py` | the memoryless sequence detector's events |
   | `replay_detection_comparison/carey/<run_id>/` | `carey_root()` | `scripts/detection/run_carey_detection.py` | the Carey detector's events |
   | `replay_detection_comparison/inventory/<run_id>/` | `inventory_comparison_root()` | `scripts/detector_comparison/run_inventory_comparison.py` | the detectors' inventories compared |
   | `replay_detection_comparison/event_features/<run_id>/` | `event_features_root()` | `scripts/detector_comparison/run_event_features.py` | per-event features for the comparison |
   | `content_maps/` | `processed_data_dir()` (`paths.CONTENT_MAPS_DIR`) | `scripts/replay_models/content/draw_content_maps.py` | the content maps, working views for the lab and the source of Figure 5 and S5s: the frames' diagram, the pages, the events in the frame, the values drawn, the readings and a manifest ([content_series.md](content_series.md#the-content-maps)) |

2. **Results**: the reported values (`paper/reported/<summary>.json`, listed in
   `paper/reported/questions.md`).

3. **Figures**: `paper/figures/<topic>/` (publication) — see above.
