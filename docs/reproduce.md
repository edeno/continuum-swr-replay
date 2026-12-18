# Reproduce the analyses

How to rebuild the paper's results, from the recordings to the PDF. Run every
command from the repository root. This page is the one ordered path: each step
lists the scripts that make an output, what reads it, and what it needs. Where
two steps do not depend on each other, the page says so and they can run in
either order. [Data lineage](data-lineage.md) lists, for each output folder, its
writer and its readers; [Figure pipeline](figure-pipeline.md) lists each figure's
panels and tests.

There are five levels, each needing more than the one before:

| What | Command | Needs |
| --- | --- | --- |
| Build the PDF | `make manuscript` | LaTeX |
| Write the reported numbers into the LaTeX macros and the docs | `make reported-values` | the committed summaries; Python |
| Rebuild the summaries and the main figures | `make summaries`, `make figures` | the lab's processed data |
| Before a milestone (a draft to the co-authors, submission, a release): check that every summary is current with the code and its inputs | `make release-check` | the committed summaries; Python; the lab's processed data (`make release-check ARGS=--code-only` checks the code alone, without it) |
| Rebuild everything, from the recordings | [the full rebuild](#the-full-rebuild) | the lab's Spyglass database, the NWB files, GPUs |

There is no public reproduction yet: every analysis reads the lab's data.
Archiving the analysis tables so that others can rebuild the figures and the
summaries is planned (see `TODO.md`).

## Current state

- All twelve figures the manuscript includes (Figures 1 to 7 and Supplementary
  Figures S1 to S5) have committed renders under `paper/figures/`.
- Figures 2, 3 and Supplementary Figures S2 and S3 render without `--draft` since
  the table rebuild of 2026-12-12: their per-epoch event inputs (steps 8 and 9
  below) hold the analyzed epochs. Their committed renders were made that way on
  2026-12-14. The option stays for inputs made before the rebuild
  ([figure-pipeline.md](figure-pipeline.md), "Draft renders").
- Figures 4, 5, 6, 7 and Supplementary Figures S4 and S5 are drawn from pinned
  runs of the model series on the real data (the constants
  `RATE_SERIES_RUN`, `CONTENT_SERIES_RUN`, `MPFC_SERIES_RUN` and the held-out
  stages in `src/continuum_swr_replay/pinned_runs.py`). The rate and content runs are
  those of the rebuild of 2026-12-12 and the mPFC run that of 2026-12-13. None of
  them is a draft (the lead's decisions of 2026-12-13 for the rate and content
  runs and of 2026-12-14 for the mPFC run).
- The five summaries were rebuilt on the rebuild's tables and runs (2026-12-13 and
  2026-12-14). The `make summaries` loop stops at the first summary that fails;
  build each summary alone with `scripts/reported/summarize.py --summary <name>`
  (step 12).

## Requirements

- **Python environment.** [uv](https://docs.astral.sh/uv/getting-started/installation/)
  and the committed `uv.lock`; `.python-version` selects Python 3.11.
  `make sync` installs the analysis environment and `make sync-dev` adds the
  development tools. The decoders and the model series' fit and held-out stages
  run on NVIDIA GPUs; install the CUDA build of JAX and the decoders' GPU cluster
  (`dask-cuda`) with `uv sync --frozen --inexact --extra gpu` (Linux only;
  `--inexact` keeps the development tools).
  The package may instead be installed non-editable (a wheel); the scripts are then
  run from inside a checkout, or with `$CSR_REPOSITORY_ROOT` naming one
  (`continuum_swr_replay.paths.repository_root`).
- **LaTeX.** `latexmk`, `pdflatex` and BibTeX, from TeX Live or MacTeX, for
  `make manuscript`.
- **The lab's data.** Loading a session (`load_data`) queries the lab's
  Spyglass database and reads its NWB files (a DataJoint configuration,
  `dj_local_conf.json`). The scripts that read it are marked "database" in the
  steps below: the artifact, SWR, Carey and memoryless detectors, the decodes, the
  table builds and `build_qvals_table.py`, `store_example_session.py`, the held-out
  evidence runs, `measure_event_gamma.py` and Supplementary Figure S4's script
  (beam breaks and pump onsets). The other scripts, and every figure script but
  S4's, read stored outputs under the processed-data root.
- **The processed-data root.** Every script reads and writes under one root,
  `$CSR_PROCESSED_DATA_DIR` if it is set, else the checkout's `Processed-Data/`
  (`continuum_swr_replay.paths.processed_data_dir`). Point it at the shared copy
  to reuse existing outputs:

  ```bash
  export CSR_PROCESSED_DATA_DIR=/path/to/Processed-Data
  ```

## The full rebuild

All scripts are in `scripts/`; commands run with `uv run --frozen python <script>`.
A run id that a step prints (a run is named by the first 12 characters of the
commit it ran at) is written `<... run id>`; the steps that read it take it from
a flag or from a constant in `src/continuum_swr_replay/pinned_runs.py` (named in the
step). After a change to the table code, start at step 4; after a change to
fitting code only, start at step 11.

**1. Cohort.** The analyzed epochs are the register's
(`data_loaders/epoch_register.csv`; [epoch_register.md](epoch_register.md)). Every
writer of a per-epoch output makes those epochs and refuses one it cannot make;
a complete run removes from its folder the files of epochs outside the cohort
and names them in its log.

**2. Artifacts and SWRs** (database, CPU).
- `detection/run_artifact_detection.py`: the artifact mask, `artifact_intervals/<run id>/`.
- `detection/run_swr_detection.py`: the four SWR inventories (Kay, Karlsson, Yu,
  Zugaro), `replay_detection_comparison/swr/<run id>/`, masked by the artifact run.
- Then set the two pins the decoders read: `ARTIFACT_INTERVALS_RUN` and
  `SWR_INVENTORY_RUN` in `pinned_runs.py`. A decode refuses to start without them.
  Run the artifact script first: the SWR script reads `ARTIFACT_INTERVALS_RUN`
  when it starts.

**3. Decodes** (database, GPUs). `decoding/run_decoding_bandit.py` (the
non-local detector; see [Decoding](#decoding) below for flags and outputs). It
writes `{epoch_id}_results.nc`, `_detector.pkl`, `_environment.pkl` and
`_80_data_over_time.pkl` to the root. Everything below except step 7 depends on them.
When the event rules change (`tables/versions.py:EVENT_RULES_VERSION`), the frames
(`_80_data_over_time.pkl`) are remade from the stored decodes on CPU, without a
re-decode: see [Remaking the frames](#remaking-the-frames-from-the-stored-decodes).

**4. Tables** (database), in this order:
1. `tables/prepare_replay_content_data.py --stop-only`: the stop table;
2. `behavior/build_qvals_table.py --write`: the qvals table (needs the stop table);
3. `tables/prepare_replay_content_data.py`: the event, event x arm, event x patch,
   event sequence and stop tables (needs the qvals table). A build also writes the
   session cache `replay_content/_session_cache/`, each session's trials and port
   experiences, from which later steps read the well visits without the database.
   `--from-cache` rebuilds after a covariate-only change in minutes.

The tables share event ids and are rebuilt together. Per-animal shards are
joined by `tables/assemble_replay_content_shards.py`, and
`tables/write_regeneration_manifest.py` checks a candidate bundle against a
baseline. `make refits ARGS=--dry-run` lists what `workflows/run_refits.py`
rebuilds (the tables of this step).

**5. The other detectors on the decodes.** Needs steps 2 and 3. Steps 5a and 5b
do not depend on each other.
- 5a. `detection/run_carey_detection.py` (database, CPU): Carey's SWR detector on
  the SWR runner's inputs, `replay_detection_comparison/carey/<run id>/`.
- 5b. `detection/run_memoryless_detection.py --all --run-seed 20260922` (database;
  `--cuda_visible_devices` runs epochs on GPUs): the sliding-window (Widloski and
  Foster) detector at the 5 ms step, `replay_detection_comparison/memoryless/<run id>/`
  (the pinned run's name ends in its seed, `-seed20260922`).
- 5c. `detector_comparison/run_inventory_comparison.py --carey-run-id <carey run id> --memoryless-run-id <memoryless run id>`:
  the nine inventories compared epoch by epoch, `replay_detection_comparison/inventory/<run id>/`.
  `detector_comparison/report_inventory_comparison.py --run-id <inventory run id>`
  writes its report tables (`directional_by_animal.csv` is read by the events summary).
- 5d. `detector_comparison/run_event_features.py --inventory-run-id <inventory run id>`
  (needs the stop table of step 4): each compared event's features,
  `replay_detection_comparison/event_features/<run id>/`. Then set
  `EVENT_FEATURES_RUN` and `STATE_SPACE_FEATURES_RUN` in `pinned_runs.py` to the run (the
  scripts below read it: those with `--event-features-run
  <event-features run id>` take it as a flag, `measure_event_speed.py`,
  `measure_content_along_arms.py`, `measure_content_mass_along_arms.py`,
  `measure_event_start_and_rest_theta.py` and `measure_ripple_class_structure.py`
  read `STATE_SPACE_FEATURES_RUN`, and Figure 2 reads `EVENT_FEATURES_RUN`).
- 5e. `detector_comparison/add_state_shares.py --event-features-run <event-features run id>`:
  each event's state shares, beside the run (the events summary reads them).
- 5f. `detector_comparison/measure_exposure_in_well_visits.py --event-features-run <event-features run id>`
  (needs step 4's session cache): the non-local detector's exposure inside the
  well visits (the events summary reads it).

**6. Decode quality** (CPU, needs steps 3 and 4's session cache).
`decoding/measure_decoder_quality.py --n-workers 8`: the Local-state decoding
error, state fractions and calibration, `decoder_quality/` (Supplementary Figure
S2 d and the events summary read it).

**7. Simulations** (no recordings; they do not depend on steps 2 to 6). The
detectors against replays of known shape: `detection/sweep_memoryless_detection.py`
writes `paper/reported/inputs/detection/detection_sweep_summary.csv` (Supplementary
Figure S1 b to d and the detection summary read it),
`detection/sweep_memoryless_controls.py` the controls' summary and
`detector_comparison/sweep_memoryless_heldout.py` the held-out summary (the
detection summary reads both; no figure draws them).
`checks/compare_memoryless_to_reference.py` checks the sliding-window port against
the published code's arithmetic (writes
`paper/reported/inputs/detection/reference_check_summary.csv`; no summary reads it).
Supplementary Figure S1 (`figures/generate_supp_figure01.py`) draws from the sweep
summary and writes `memoryless_comparison_recording.json` beside it, which the
detection summary reads; Figure 1 (`figures/generate_figure01.py`) reads nothing.

**8. Held-out evidence** (the restriction and tetrode runs are in
`scripts/event_evidence/`; the two GPU runners take `--gpus`; steps 8.1 to 8.6 are
in this order). All read the decodes (3); 8.3 to 8.7 also read the event table (4).
1. `score_nonlocal_restriction.py --gpus <cards>` (database, GPU): the four
   restriction decoders (local-only, SWR-only, full, SWR-allowed), `event_nonlocal_restriction/`;
2. `measure_bin_facts.py --workers 6` (database; needs 1): each bin's spikes,
   well-visit flag and SWR-observed flag, `event_bin_facts/`;
3. `measure_event_participation.py` (database): the tetrode participation of each
   event and its Local-rest control, `event_participation/`;
4. `detect_heldout_events.py` (needs 1, 2): events detected from the held-out
   decode and time sums, `event_nonlocal_restriction_heldout_events/` (Figure 2 k);
5. `score_tetrode_holdout.py --gpus <cards>` (needs 3): the held-out tetrode score,
   `event_tetrode_holdout/` (Figure 2 j);
6. `sum_nonlocal_restriction_windows.py` (needs 1, 2, 3, 5): the restriction scores
   over the canonical windows, `event_nonlocal_restriction_windows/`;
7. `score_event_likelihood_advantage.py` (needs 3; stored files only): the spike
   likelihood at the decoded and the actual positions, `event_likelihood_advantage/`;
8. `run_state_evidence.py` (database, CPU workers): held-out spike evidence for each
   decoder state; writes `Processed-Data/_refresh_<date>/state_evidence`; set
   `STATE_EVIDENCE_RUN` in `pinned_runs.py` to the `_refresh_<date>` folder. Then
   `split_state_evidence_by_swr.py <that state_evidence folder>` splits the non-local
   bouts by SWR, and `summarize_state_calibration_in_visits.py` summarizes the
   calibration inside the well visits (`state_calibration_in_visits/`; Figure 2's
   supplement a);
9. `analyze_event_spike_evidence.py --all --jobs 8` (database; run in tmux:
   `tmux new -s event_spike_evidence 'uv run --frozen python scripts/event_evidence/analyze_event_spike_evidence.py --all --jobs 8'`;
   one process per epoch, and a stopped run is resumed by running it again):
   each event's and each matched quiet window's
   spike evidence, `event_spike_evidence/<epoch>/` (the events summary and
   `measure_ripple_class_structure.py` read it).

With two workers on a card (`--workers-per-gpu 2`), the largest epochs can run out of GPU memory; run the
same command again with `--workers-per-gpu 1`. Each runner reruns only the epochs whose record is not `ok`.
Steps 8.4 and 8.6 read another per-bin facts run with `--bin-facts-dir` (and another restriction run with
`--restriction-dir`); with `--output-dir`, a trial of the CPU steps writes nothing under the data root.
The restriction run in `Processed-Data/event_nonlocal_restriction` was made in two passes: the three
decoders fit by EM, then all four scored again under those stored fold fits (no EM), the pass that is
the run (its records hold each fold's fit). The same pass scores a new decoder under the run's fits
into a folder of its own:

```bash
uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py --from-stored-fit Processed-Data/event_nonlocal_restriction --output-dir <new folder> --gpus 1 2 4 5
```

**9. Event measurements on the decodes** (CPU, stored outputs; they need step 4's
event and sequence tables and session cache and step 5d's run, and do not depend on
step 8 except where named; the scripts of one group can run in any order).
In `scripts/event_properties/` unless named otherwise; `--n-workers` sets the processes.
- Figure 2: `measure_trigger_windows.py --event-features-run <event-features run id>`
  (the windows around event starts and No-Spike starts, `event_trigger_windows/`);
  `measure_nonlocal_by_signal.py --event-features-run <event-features run id>`
  (`nonlocal_by_signal/`); `measure_state_by_signal.py --event-features-run <event-features run id>`
  (`state_by_signal/`); `measure_brain_state_reference.py --event-features-run <event-features run id>`
  (each epoch's running and quiet-rest levels, `brain_state_reference/`);
  `scripts/decoding/store_example_session.py` (database: the example epoch's ripple
  trace and HPC spikes, `example_session/<epoch_id>/`, also read by Supplementary Figure S3).
- Figure 2's supplement: `scripts/decoding/measure_nonlocal_probability.py --event-features-run <event-features run id>`
  (`nonlocal_probability/`), `sweep_event_rule.py --event-features-run <event-features run id>`
  (`event_rule_sweep/`).
- Figure 3 and Supplementary Figure S3: `measure_event_speed.py` (`event_speed/`),
  `measure_content_along_arms.py` (`content_along_arms/`),
  `measure_event_gamma.py` (database: the gamma pass, `event_gamma/`), then
  `measure_gamma_trigger_windows.py --event-features-run <event-features run id>`
  (needs `event_gamma/`; `event_gamma_trigger_windows/`).
- Figure 3 (e to g) and S3: `measure_content_mass_along_arms.py` (`content_mass_along_arms/`).
- The events summary only: `measure_event_start_and_rest_theta.py`
  (`event_start_rest_theta/`), `measure_content_place_rate.py` (`event_content_place_rate/`),
  `measure_ripple_class_structure.py measure`, then `... analyze` (needs step 8.9;
  `ripple_class_structure/`), and `bootstrap_event_properties.py`
  (`event_property_bootstrap/`).

**10. Figures of Parts 1 and 2.** Each after the last thing it reads; all in `figures/`.

| Figure | Command | Reads (steps) |
| --- | --- | --- |
| 1 | `generate_figure01.py` | nothing |
| S1 | `generate_supp_figure01.py` | the sweep summary (7) |
| 2 | `generate_figure02.py` | event table (4); `example_session` and `event_trigger_windows`, `brain_state_reference`, `nonlocal_by_signal`, `state_by_signal` (9); the event features run (5d); `event_participation`, `event_tetrode_holdout`, `event_nonlocal_restriction_heldout_events`, `event_nonlocal_restriction` and `event_bin_facts` (8); the example session's decode (3) |
| S2 | `generate_supp_figure02.py` | `state_calibration_in_visits` (8.8), `event_trigger_windows`, `nonlocal_probability`, `event_rule_sweep`, `nonlocal_by_signal`, `state_by_signal` (9), `decoder_quality` (6), the event table (4), and the step 8 runs Figure 2 reads |
| 3 | `generate_figure03.py` | event table (4), `event_speed` and `content_mass_along_arms` (9), one epoch's decode environment (3) |
| S3 | `generate_supp_figure03.py` | event table (4), `event_speed`, `content_along_arms`, `content_mass_along_arms`, `event_gamma`, `event_gamma_trigger_windows` (9), the example session (9) |

**11. Part 3 and Part 4, the model series** (each reads the tables of step 4 and
its session cache; the rate and content series do not depend on each other,
the mPFC series reads the lab's sorted mPFC units from the database in its cohort
stage). A run is planned with `<family> plan --run-id <id> --response real --allow-real-response`
(the settings and commands of the run the figures read are in
[rate_series.md](rate_series.md#the-run-the-figures-read),
[content_series.md](content_series.md#the-run-the-figures-read) and
[mpfc_series.md](mpfc_series.md#the-run-the-figures-read)), then its stages
run with `scripts/replay_models/launch_series.py --run-dir <run folder> --stages <stages> [--gpus <cards>] --go`.
The stages, in order: `cohort fit read rates summarize` and, for the held-out gains,
`heldout heldout_summary`, and for the content series' Supplementary Figure S5 f,
`checks checks_summary`. The three planners are
`replay_models/rate/fit_rate_series.py`, `replay_models/content/fit_content_series.py`
and `replay_models/mpfc/fit_mpfc_series.py`; the stage scripts beside them are
`read_*_series.py` and `assess_*_series.py`. The figures read the runs pinned in
`pinned_runs.py`:

| Run (constant) | Read by |
| --- | --- |
| rate series: `RATE_SERIES_RUN`, held-out stage `RATE_SERIES_HELDOUT` | Figures 4 and 6, S4 |
| content series: `CONTENT_SERIES_RUN`, held-out stage `CONTENT_SERIES_HELDOUT` | Figures 5 and 6, S5 |
| mPFC series: `MPFC_SERIES_RUN`, held-out stage `MPFC_SERIES_HELDOUT` | Figure 7 |

A figure script takes another run with `--rate-run-dir`, `--content-run-dir` or
`--run-dir`. Do not name a new run in `pinned_runs.py` until it is the one the
summaries should read.

**12. Figures of Parts 3 and 4.** After step 11 (S4's script also reads the lab
database: the beam breaks and pump onsets of its example session).

| Figure | Command | Reads |
| --- | --- | --- |
| 4 | `generate_figure04.py` | the rate run and its held-out stage (no event input, so no `--draft`) |
| 5 | `generate_figure05.py` | the content run and its held-out stage |
| 6 | `generate_figure06.py` | the rate run and the content run, with their held-out stages; for panel a, the content run's cohort files and the decode files of the epochs of the visits that pass the rule's first criteria (`results.nc`, the environment and the decode frame) |
| S4 | `generate_supp_figure04.py` | the rate run and its held-out stage; the decode frame and environment of its example epoch; database |
| S5 | `generate_supp_figure05.py` | the content run (with its `checks` summary), the rate run's cohorts, the event arm table and the decode frame of its example epoch |
| 7 | `generate_figure07.py` | the mPFC run and its held-out stage |

`figures/generate_all_figures.py` (`make figures`) draws Figures 1 to 7 in one go;
with `--include-supp` (`make figures-all`) it then draws Supplementary Figures S1 to S5.

**13. Summaries, macros, PDF.** Rebuild the five summary files, write their
values into the LaTeX macros and the docs, and build the PDF. The summaries and
what they read:

| Summary | Reads |
| --- | --- |
| `survey` | the survey CSV in `paper/tables/` (no lab data) |
| `detection` | the detection sweep, controls and held-out summaries and the recording numbers in `paper/reported/inputs/detection/` (7); the held-out tetrode run `STATE_EVIDENCE_RUN` (8.8); the pilot epoch of the memoryless run `MEMORYLESS_PILOT_RUN` (5b) |
| `events` | the event table and the outputs of steps 5 to 9 (the list is `EventsInputs` in `src/continuum_swr_replay/paths.py`) |
| `behavior` | the rate and content runs and their held-out stages (11) |
| `mpfc` | the mPFC run and its held-out stage (11) |

```bash
uv run --frozen python scripts/reported/summarize.py --summary survey   # likewise detection, events, behavior, mpfc
make summaries        # the same for each summary; stops at the first one that fails
make reported-values  # scripts/reported/emit_reported_values.py
make manuscript
```

`make reported-values` lists every number that changed, on the screen and in
`paper/reported/changes.md`. Read that list before committing.

Each summary records the files of the checkout that built it: the package
modules and data files the build loaded and the inputs the repository tracks
(the literature table, the committed sweep summaries), with their digests,
the commit, and the digest of `uv.lock`. A summary in `paper/reported/` is
built from committed files: `summarize.py` writes nothing there when one of
those files differs from the commit (commit first; `--output-dir` elsewhere
makes a trial build). A docstring or comment edit does not make a summary
stale.
`make reported-values` names a summary whose code has changed since, but never
refuses it. `make release-check` fails on a missing summary file, a summary with
no code record, a stale one, one whose single-file inputs changed or are absent,
one with tag problems, a pending value the manuscript cites, a
`paper/reported_values.tex` that is not what the summaries give, or a committed
figure whose record (`<figure>.provenance.json`) says it was drawn from
uncommitted code, as a draft, or from a series run other than the pinned one, or
whose PDF embeds a font other than Arial (`reported.release.figure_problems`;
render it again: the figure style falls back to DejaVu Sans without an error on a
machine whose matplotlib does not find Arial). Run it at a
milestone where the processed data is (`make release-check ARGS=--code-only` skips the inputs), then
rebuild only the summaries it names.

**Walk-throughs.** Figure 2: steps 1 to 4, 5a to 5d, 8.1 to 8.6, 9 (Figure 2 group), then
`generate_figure02.py`. Figure 5: steps 1 to 4, then 11 for the content series
(`cohort fit read rates summarize heldout heldout_summary`), then `generate_figure05.py`.
Supplementary Figure S3: steps 1 to 4, 5a to 5d, 9 (the Figure 3 group and `measure_content_mass_along_arms.py`,
and `store_example_session.py`), then `generate_supp_figure03.py`.

## Decoding

The main analysis workflow is in `scripts/decoding/run_decoding_bandit.py`, which performs continuum decoding using non-local detection algorithms. The runner it decodes with (`RUNNER`), the read of an epoch's data and the frame made from a decode are in `src/continuum_swr_replay/analysis/detection/decode_frame.py`.

### Decoding Workflow

1. **Load data**: Use `load_data()` to get all session data
2. **Set up environment**: Create `Environment` with place bins and track graph
3. **Select training data**: Exclude ripple times or use all data (via `get_training_timepoints()`)
4. **Perform decoding**: Use detector-specific methods:
   - `NonLocalClusterlessDetector` for HPC (uses waveform features)
   - `NonLocalSortedSpikesDetector` for mPFC/OFC (uses sorted spikes)
5. **Organize results**: Compute derived measures (ahead/behind distance, HPD)
6. **Save outputs**: Results as NetCDF (.nc), models as pickle (.pkl)

### Key Decoding Parameters

| Setting | Value | Defined in |
| --- | --- | --- |
| Place bin, linearized track | 2.0 cm | `continuum_swr_replay.parameters.PLACE_BIN_SIZE_1D` |
| Place bin, 2-D | 3.5 cm | `continuum_swr_replay.parameters.PLACE_BIN_SIZE_2D` |
| Position standard deviation of the encoding model | √12.5 ≈ 3.54 cm | `continuum_swr_replay.parameters.POSITION_STD` |
| Waveform-feature standard deviation (clusterless HPC) | 24 µV | `continuum_swr_replay.parameters.WAVEFORM_STD` |
| Local state's position standard deviation | 2.5 cm | `continuum_swr_replay.parameters.LOCAL_POSITION_STD` |
| GPU block size | 1024 | `continuum_swr_replay.parameters.BLOCK_SIZE` |
| Training data | `no_ripple` | `continuum_swr_replay.decoding.identifiers.DEFAULT_TRAINING_TYPE` |
| Non-local probability threshold for events | 0.8 | `continuum_swr_replay.parameters.DEFAULT_NON_LOCAL_THRESHOLD` |

The discrete transitions are stationary: `--non_stationary` (speed as a transition
covariate) is refused until non_local_detector can save such a model
(`continuum_swr_replay.decoding.transitions.NON_STATIONARY_REFUSAL`).
`tests/repository/test_documented_values.py` checks this table against the code.

### Command-Line Usage

```bash
# Decode all sessions for an animal
uv run --frozen python scripts/decoding/run_decoding_bandit.py --animal chimi --brain_area HPC

# Decode specific session
uv run --frozen python scripts/decoding/run_decoding_bandit.py --animal chimi --date 20200212 --epoch 02_r1

# Overwrite existing results
uv run --frozen python scripts/decoding/run_decoding_bandit.py --animal chimi --overwrite
```

### GPU and Distributed Computing

The script uses Dask with CUDA for GPU-accelerated parallel processing:

```python
# Automatically sets up LocalCUDACluster
# Configure visible GPUs via command line
--cuda_visible_devices "0,1,2,3"  # Use specific GPUs

# Set XLA memory fraction (done automatically in script)
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.99"
```

Multiple sessions are processed in parallel using `dask.delayed` and `dask.compute`.

### Output Files

Results are saved to `--save_dir`, by default `paths.processed_data_dir()` (`$CSR_PROCESSED_DATA_DIR`, else the checkout's `Processed-Data/`):

- `{epoch_identifier}_results.nc` - Decoding results (xarray Dataset)
- `{epoch_identifier}_detector.pkl` - Fitted detector model
- `{epoch_identifier}_environment.pkl` - Environment configuration
- `{epoch_identifier}_{threshold}_data_over_time.pkl` - Derived time series data

Logs are written to `logs/{epoch_identifier}.log` with git hash for reproducibility.

### Remaking the frames from the stored decodes

A change of the event rules (the non-local and MUA labels,
`tables/versions.py:EVENT_RULES_VERSION`, stamped into each frame by `organize_results`
of `analysis/detection/decode_frame.py`
and checked where a frame is read) needs every `_80_data_over_time.pkl` remade, not a
re-decode. The remake mode reads each analyzed epoch's stored `results.nc` and detector
(never written), loads the epoch with `load_data` as a decode does (database, read
only) and writes the frame `organize_results` makes. It starts no cluster, imports no
`dask_cuda` and runs JAX on the CPU with no GPU visible; the epochs run in `--jobs`
spawned processes, one epoch per process. The remake and its check are
`analysis/detection/frame_remake.py`; the decoding script is their command line.

```bash
# remake every analyzed epoch's frame into a staging folder (required; the stored
# frames' folder is refused unless --in-place is given)
python scripts/decoding/run_decoding_bandit.py --remake-frames <out> --jobs 8
# the proof before the frames are swapped in
python scripts/decoding/run_decoding_bandit.py --check <out> --jobs 8
```

`--decode-dir` reads the stored decodes from another folder (default the data root),
`--epochs` remakes some epochs only, and an epoch with an `ok` record of the same
settings is not remade again unless `--overwrite`. The frames go to `<out>` under
their decode names; `<out>/frame_remake/` holds each epoch's record, the
`manifest.json` (per epoch the sha256 of the stored `results.nc`, detector and frame
and of the new frame, the event-rules stamp, the rows, `wall_clock_s` and
`peak_rss_gib`; the run's settings, the SWR source's pins and the code's commit), the
logs and the check's `check.json`. A failed epoch (a missing or unreadable decode) is
recorded and the run goes on, then exits with an error naming it.

`--check` compares each remade frame with the stored one (after checking that both
files are the ones the manifest recorded) and fails, naming the epoch and the column,
unless the time index is equal, values differ only in `non_local_event` and `MUA_event`,
the only columns gone are the decode's event counts (`analyzed_time`'s
`DECODE_SWR_COUNT_COLUMNS`, `DECODE_EVENT_COUNT_COLUMNS`, which `with_swr_source` no
longer writes), the only new column is `in_excluded_time`, and the frame carries the
current stamp. `theta_power_zscore` and `run_speed_baseline` are compared as every reader
takes them, without the artifact mask (`analyzed_time.normalized_outside_mask`): a remade
frame holds those values, and one stored earlier may hold the decode's. Within the two
label columns every remade event must be a stored one (same first and last time and rows;
the labels are renumbered, so the rows whose label differs are many more than the dropped
events'), or one that the speed rule now admits (every speed at most 4 cm/s and one
exactly 4). Every dropped event's run must be shorter than the minimum on the grid (8
samples), and no remade event's run may be: a non-local event's rows, an MUA event's
longest run of `MUA_zscore` at or above the HSE threshold, the core the detector extends
to the mean. `check.json` says whether
the remake covers every analyzed epoch (`complete`). Moving the new frames into place is a separate step, not the remake's.

## What is committed

| Committed | Made by |
| --- | --- |
| `paper/reported/<summary>.json` | `make summaries` |
| `paper/reported_values.tex`, `paper/reported/questions.md`, the inline values in `docs/` and `paper/` | `make reported-values` |
| `paper/tables/table_s1_literature.tex` (Supplementary Table S1) | `scripts/figures/generate_supp_literature_table.py`, from the survey CSV beside it, which is edited by hand |
| `paper/main.pdf` | `make manuscript` |
| Final figures under `paper/figures/` (each listed in `.gitignore` as an exception) | the figure scripts |

Decodes, tables, fits, logs and every other file under the processed-data root
are not committed. After a change that alters results, commit the summaries,
the macros, the docs they fill and the rebuilt PDF together.

[Figure pipeline](figure-pipeline.md) gives each figure's script, inputs and tests;
the question list gives the questions and values each figure shows.
