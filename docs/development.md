# Development guide

How this repository is organized and the rules for working in it: the task and
data model, the code layout, the analysis conventions, and how reported numbers
are produced. `CLAUDE.md` imports this file, so the assistant works from the same
rules; edit them here.

## Project Overview

This is a neuroscience research project analyzing continuum replay during Sharp Wave Ripples (SWR) in a spatial bandit task. The project processes and analyzes neural recordings from multiple brain regions:

- **HPC** (Hippocampus CA1): Uses clusterless decoding with spike waveform features
- **mPFC** (Medial Prefrontal Cortex): Uses sorted units
- **OFC** (Orbitofrontal Cortex): Uses sorted units

Data is stored in NWB (Neurodata Without Borders) format and managed through the Spyglass neuroscience data pipeline.

For a detailed description of the behavioral task, training protocol,
implant, and recording setup, see
[docs/task_description.md](task_description.md).

### Replay terminology

**Replay includes stationary representations as well as trajectories.** The project
lead explicitly clarified this on 2026-11-12. Stationary refers to the represented
location remaining stable, not to the animal's movement. Do not restrict replay
to moving or sequential representations. Use "trajectory replay" or "sequential
replay" for a narrower analysis or comparator that requires a trajectory. Validate
spatial content in stationary events as well as trajectories; absence of movement
in represented space does not by itself make an event a non-replay control.

## Development Setup

This project uses **uv** for package management (not pip/conda). Install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the
repository root:

```bash
make sync-dev   # the locked environment (uv.lock) with the development tools
make check      # what CI runs: format check, lint, the full test suite
```

`make help` lists every target. `make sync` installs the analysis environment
without the development tools; the GPU build is `uv sync --frozen --inexact --extra gpu`
(Linux only). Commands run inside the environment with `uv run --frozen`, which
uses the locked versions and does not re-solve them.

### Code Quality Tools

- **ruff** formats and lints `src/`, `scripts/` and `tests/` (`make format`).
  CI fails on unformatted code. Notebooks and the vendored `.claude/skills/`
  are not formatted.
- **pre-commit** runs ruff and the basic file checks on each commit. Install the
  hook once with `uv run pre-commit install`.
- **pytest** runs the suite in `tests/` (`uv run --frozen pytest`). The full
  suite takes about 8 minutes on an Apple-silicon laptop; run a single file
  while working. On macOS, 15 tests of the CPU-pinning runners
  (`test_run_memoryless_detection.py`, `test_run_refits.py`) are skipped because
  `os.sched_getaffinity` exists only on Linux; CI runs on Linux, where they run.
- **mypy** is configured but does not pass yet, so neither CI nor pre-commit
  runs it (see `TODO.md`).

```bash
uv run --frozen pytest tests/scripts/checks/test_epoch_register_doc.py
uv run --frozen ruff check src scripts tests
uv run --frozen mypy src/
```

## Project Structure

```
src/continuum_swr_replay/
├── data_loaders/          # Data loading from Spyglass/NWB (load_data in bandit_task.py)
├── analysis/              # Analysis modules
│   ├── behavior/          #   what the animal did: covariates/ (behavioral covariates, qvals_table), design constants, track lookups
│   ├── event_tables/      #   the canonical event, arm, patch, stop and time-bin tables and their contracts
│   ├── replay_models/     #   the Part 3 models: rate/, content/, coupling/, choice/, and the shared model ladders, fitters and fit statistics
│   ├── regression/        #   the shared fitter, arrays in and fits out: likelihoods, penalized Newton, pooled REML penalties, P-splines, terms, support, collinearity, the loop over the units of the fit and its record, contrasts, folds, bands
│   ├── contfrag/          #   Continuous-Fragmented classifier analysis
│   ├── event_definition/  #   the rule: analyzed time, immobility, the non-local event rule, the SWR source, decode masks, classified event table, cohorts
│   ├── detection/         #   the detectors: SWR, Carey, artifacts, memoryless sequence, R-T, the non-local detector on a decode, Figure 1's simulated run
│   ├── detector_comparison/ # the inventories compared on the same recordings
│   ├── decode_quality/    #   is the decode trustworthy: decoding error, state fractions, calibration, posterior summaries
│   ├── event_evidence/    #   are the events real: held-out spike evidence
│   ├── event_properties/  #   what the events are like; SWR vs non-SWR
│   ├── pfc/               #   mPFC/OFC unit analysis
│   ├── constants.py       #   analysis constants and defaults
│   ├── literature_survey.py #  the replay-study survey's modes, ranges and method shares
│   └── shared_statistics.py #  statistics that know nothing of the task
├── decoding/              # decode configs and detector classes, transitions, the fit (fit.py), identifiers and file names, the results.nc reader and load_results, a saved decode's encoding model (encoding_model.py)
├── runs/                  # run infrastructure: provenance, CLI, batch loops, BLAS thread pin (threads), JAX device choice (device)
├── tables/                # canonical tables: schema, row ids, parquet I/O, atomic writes, parity
├── visualization/         # Plotting utilities; palettes.py holds COLORS, figure_utilities.py the publication-figure helpers, simulated_run_panels.py what Figure 1 and its companion share, publication_style.py the paper figures' style, sizes and checks, panel_layout.py where panels and their letters sit
├── intervals.py           # interval algebra: overlap conventions, masks, spike binning
├── columns.py             # require_columns, the one check that a table carries the columns a step reads
├── reported/              # reported numbers: the summary builders (survey and detection, and events/, behavior/ and mpfc/, packages with one module per subject), the question list, values, the code record, rounding, the macro emitter, Table S1
├── parameters.py          # global parameters
├── paths.py               # data roots, read at call time from $CSR_PROCESSED_DATA_DIR (processed_data_dir(), ...), the pinned runs (*_RUN), canonical table names, table_path()
└── data_types.py          # shared type definitions

scripts/                   # Analysis scripts, grouped by domain — see scripts/README.md
├── decoding/  detection/  tables/  behavior/  replay_models/{rate,content,coupling,choice}/  figures/  workflows/  checks/  pfc/  reported/
└── exploratory/           #   unsupported one-offs (_*.py)
paper/                     # The manuscript — see paper/README.md
├── main.tex  main.pdf     #   LaTeX source and the built PDF (make manuscript)
├── reported/              #   <summary>.json summaries every reported number is read from
│   └── inputs/            #     the tracked input files a summary reads (today the detection sweep summaries)
├── reported_values.tex    #   generated macros, one per reported number (make reported-values)
├── tables/                #   Supplementary Table S1 and the literature survey CSV it is built from
└── figures/<topic>/       #   Publication figures in topic subdirs (no loose files)
Makefile                   # Common tasks: make help
docs/                      # Published reference — see docs/README.md for the doc-type→home scheme
├── design/               #   scientific/methodological design specs (human-discoverable)
├── history/              #   where moved code and data went
└── known_issues/
.claude/docs/              # Agent-process history (plans, reviews, dated audits); a reader's evidence is in docs/
├── plans/                #   phased implementation plans
└── reviews/              #   code/methods review reports and point-in-time audits
.claude/research/          # Exploratory scratch analyses + *_outputs/ figures
tests/                     # pytest suite — see tests/README.md
```

> Documentation homes are indexed in [docs/README.md](README.md): published/scientific
> docs live in `docs/` (incl. design specs in `docs/design/`); agent-process/scratch under `.claude/`.
> The import layering rules are in [docs/README.md](README.md) ("Code layout"); where moved
> modules and scripts went is in [docs/history/2026-module-moves.md](history/2026-module-moves.md).
> **All model ladders (rate, content, is_swr-contrast) are defined in one place —
> `src/continuum_swr_replay/analysis/replay_models/model_specs.py`** (the single source of truth;
> `docs/models_table.md` mirrors it, its rung sets enforced by
> `tests/repository/test_models_table_mirrors_specs.py` — the formulas themselves are not
> pinned by that test). Where fitted outputs / figures land is in
> [docs/README.md](README.md) ("Where results live" / "Figure outputs").

## Key Architecture Concepts

### Data Loading Pipeline (`bandit_task.py`)

The main entry point is `load_data()` which orchestrates loading all data types for a given session and epoch:

```python
load_data(nwb_file_name: str, epoch_name: str, ripple_detector_name: str = "Kay")
```

**Data flow:**

1. **Position data** - Loads DLC-tracked position, linearizes to track graph, adds task-relevant spatial variables
2. **Spike data** - Loads clusterless marks for HPC and sorted units for mPFC/OFC, filters coincident spikes
3. **LFP data** - Loads ripple-band filtered LFP, theta phase/power, computes ripple consensus trace
4. **Task events** - Loads DIO events (beam breaks, pump/reward, lights), constructs trials and well visits. The DIO events are read over the lab's interval `"<epoch> noPrePostTrialTimes"`, not over the span of the position samples. In some epochs (most of chimi's) the head position is missing for the first seconds of that interval, so a well visit can start, or lie wholly, before the first position sample. That visit keeps its first poke-in, its reward and its place in the visit order and in the reward history. Where the database has no such interval, the DIO events are read over the span of the position samples (`data_loaders/bandit_task.py`)
5. **Task variables** - Computes derived variables (time/distance to goal, path progress, reward omissions, patch changes)

Returns a dictionary containing all data types as pandas DataFrames or lists, indexed by time.

### Spatial Bandit Task Structure

The task uses a "three-legged spider" track with 6 wells organized into 3
patches. The track graph has:

- **10 nodes**: 6 wells (nodes 0-5, all degree-1 terminals) + 3 patch
  junctions (nodes 6, 7, 8) + 1 center junction (node 9)
- **9 edges (arms)**:
  - **Leaf arms** (6 total): each connects one well to its patch junction
    - arm 0: well 0 ↔ patch junction 6
    - arm 1: well 1 ↔ patch junction 6
    - arm 2: well 2 ↔ patch junction 7
    - arm 3: well 3 ↔ patch junction 7
    - arm 4: well 4 ↔ patch junction 8
    - arm 5: well 5 ↔ patch junction 8
  - **Trunk arms** (3 total): each connects a patch junction to the center
    - arm 6: patch junction 6 ↔ center junction 9
    - arm 7: patch junction 7 ↔ center junction 9
    - arm 8: patch junction 8 ↔ center junction 9

**IMPORTANT consequence**: each well is degree-1, so it touches exactly ONE
arm. `well_to_arm_set(well_i)` returns `{i}` for i in 0..5. Predictors
derived from wells (`is_prev`, `is_next`, `is_last_rewarded`) mark exactly
one of the nine arms per event — not two. The animal's `track_segment_id`
when stopped at a well also equals that same single arm, so `is_current`
collapses with `well_to_arm_set(prev_trial_to_well)`.

Task-level primitives:

- **Wells** (nodes 0-5) grouped into 3 **patches** (1-3)
- **Trials**: Runs from one well to another, may include reward at destination
- **Well visits**: Poke-in/poke-out intervals at wells
- **Patch changes**: Trials that move between different patches

Key mappings:

- `WELL_PATCH_MAPPING` (wells → patches): `{0:1, 1:1, 2:2, 3:2, 4:3, 5:3}`
- `TRACK_SEGMENT_TO_PATCH` (arms → patches): leaf arms match their well's
  patch; trunk arms carry the patch label of the leaves they join.
  `{0:1, 1:1, 6:1, 2:2, 3:2, 7:2, 4:3, 5:3, 8:3}`
- `TRACK_SEGMENT_TO_EDGE_ID`: Maps track segments to graph edge IDs

**Junction place bins**: The non_local_detector creates placeholder place
bins at track-graph junctions with `edge_id = -1` (interpolation artifacts
from `edge_spacing > 0`, not real spatial positions). Any MAP-to-arm or
posterior-to-arm computation MUST exclude these bins before argmax or
normalization — otherwise the MAP can silently land on a junction bin and
return NaN. See `map_estimate_to_arm` in
`analysis/behavior/spatial_mapping.py` for the canonical
nearest-neighbor-over-real-bins pattern.

### Data Integration with Spyglass

This project relies on the Spyglass DataJoint pipeline. Key tables used:

- `Session`, `Nwbfile` - Session metadata
- `PositionOutput`, `IntervalPositionInfo` - Position tracking data
- `TrackGraph`, `IntervalLinearizedPosition` - Spatial linearization
- `CuratedSpikeSorting`, `UnitMarks` - Spike data
- `LFPBandV1`, `LFPOutput` - LFP signals
- `RippleTimesV1` - Detected ripple events
- `DIOEvents` - Digital I/O events (beam breaks, pumps)

When modifying data loading, respect the DataJoint query patterns and restriction syntax.

**The analyses only read the lab's database.** `load_data`, `get_epoch_info` and the
other loaders fetch from Spyglass; nothing in `src/` or `scripts/` inserts, populates,
deletes, creates a schema or exports. Keep it that way. Never write to the lab's
Spyglass database without the explicit approval, from the person who owns the data, of
that specific step; a script that must write is a lab operation, documented on its own,
not part of the analysis. `tests/repository/test_no_database_writes.py` fails when code here
calls a DataJoint write method.

### Spike Data Processing

- **HPC**: Uses clusterless thresholding with waveform feature extraction. Automatically detects and removes coincident spikes across tetrodes (likely artifacts).
- **mPFC/OFC**: Uses sorted units from MountainSort4. Filters by electrode group location based on targeted_location metadata.

Spike times are organized as lists of arrays: `spike_times[brain_area][sort_group_index]`

### Canonical per-event classification table

**The non-local event rule.** A non-local event is a run of decode samples whose
summed non-local probability (Continuous plus Fragmented) is strictly above 0.8
for at least 15 ms, during which the animal is immobile throughout
(`analysis/event_definition/nonlocal_event_rule.py:detect_nonlocal_events`). The
15 ms is a count of samples (`minimum_run_samples`): the nearest whole number of
samples of the grid's median step, halves up, so 8 samples on the 2 ms decode grid.
Until 2026-11-30 it was 7 samples (see
[docs/known_issues/nonlocal_minimum_duration_rounding.md](known_issues/nonlocal_minimum_duration_rounding.md)).
The read of a decode frame refuses a frame with a shorter label
(`validate_nonlocal_event_minimum_contract`): make it again from its decode.

**One minimum on the 2 ms grid.** A 15 ms minimum on the 2 ms decode grid is 8 samples
for every detector on that grid: the non-local events and the MUA events
(`data_loaders/lfp.get_multiunit_hse`, through `intervals.minimum_duration_on_grid`)
count with `intervals.minimum_run_samples`. For the MUA events the minimum applies to
the run of the z-scored population rate at or above its threshold; the labeled event
is then extended to where the rate returns to its mean. The SWR detectors run on the
1 kHz LFP, where their 15 and 20 ms are whole numbers of samples, and keep the
package's count. Each decode frame carries the event rules its labels were made by
(`attrs["event_rules"]`, `tables/versions.py:EVENT_RULES_VERSION`, stamped by the
decode runner), and the read of a frame (`analyzed_time._frame_epoch`) refuses another
stamp or none: an MUA label's length cannot show which rule made it.

Three durations of one event are in use, and each names its convention. For the
shortest event (8 samples of 2 ms):

- the rule's count: 8 samples (15 ms, the nearest whole number of samples, halves up);
- `get_confident_times`' `duration`: the span from the first to the last sample,
  14 ms;
- the event table's `event_duration_s` (`classified_table.py`, `event_duration`):
  the span plus one step, 16 ms. The rule sweep and its reported values name a
  minimum by this one ("a shortest event of 16 ms").

The single source of truth for a non-local event's timing and its
SWR-overlap classification is
`analysis/event_definition/classified_table.py:build_classified_nonlocal_event_table`.
It produces one row per non-local event over the *full* event-label
window: the label's probability contract is **validated, not re-filtered**
(a violation raises `EventDefinitionError` rather than silently dropping
bins), so no non-local event is clipped. From that window it derives
timing, per-event speed summaries, peak non-local probability, the 3-way
`overlap_class` (and 6-way `overlap_subclass`), and the matched SWR.

**One analyzed-time rule.** *Excluded time* is the artifact mask
(`analysis/event_definition/artifact_masks.py`) widened by 0.3 s on each side
(`analysis/event_definition/analyzed_time.py:excluded_intervals`; the rule is in
`analysis/event_definition/eligibility.py`). Nothing inside it is analyzed.
An event of any kind (non-local, SWR, MUA, ContFrag label, Widloski), an
exposure second, a time bin with its history window, and a peri-event window
are used only when they lie wholly outside excluded time. An event must also
be immobile as a whole: every sampled speed finite and below 4 cm/s
(`analysis/event_definition/immobility.py`). A kept event that overlaps a dropped SWR or MUA
event is dropped too, because its overlap class is unknown.

Analyzed time is also only where there is position: a time bin, an exposure second, a stop and an event
exist only from the first to the last position sample. The well visits are not cut there (see the data
flow above): a visit that started before the first position sample labels the analyzed seconds inside it
(`visit_context`, its clocks from the true first poke-in), and the visits before it count in the visit
numbering and the reward history.

The initial experience is the same for every animal: the first visit (first poke-in) inside the lab's
interval. It is the origin of the first movement trial, so no trial arrives at it: its stops and events have
no outcome (`is_rewarded_outcome` missing) and no arrival clock, but its reward, when it has one, enters the
reward history of the later visits. The other animals' first poke is 5 s after the start of the interval and
inside the position samples; in most of chimi's epochs the first visits lie before the first position sample.

A stop or an event can begin at the first sample of the decode frame (the first position sample), where
analyzed time begins. Its start is then the start of the samples, not a real onset: the animal may have
stopped, or the event begun, earlier. Such a row is kept and is marked `starts_at_first_sample` (stop and
event tables; [covariate_dictionary.md](covariate_dictionary.md)), so a statistic of a stop's start or
duration can leave it out at the final summary.

The trial folds of the held-out scores (`analysis/regression/folds.py:task_segment_starts`) leave out the
trial departures before the decode's first sample; the stretch before the first departure inside the axis
keeps the class `BEFORE_FIRST_TRIAL`, so the segments of the axis are those of the trials inside it. A
departure more than `MAX_DEPARTURE_LEAD_S` (120 s) before the axis raises: the lab's interval starts at most
72.85 s before the first sample (all 242 epochs, 2026-11-30). Decided by the lead on 2026-11-30, as reported
by the lead's Figure 2 session.

The rule is applied once, where a decode frame is read
(`analysis/event_definition/analyzed_time.py:with_swr_source`), so every table
inherits it. Each dropped event keeps a reason
(`analysis/event_definition/analyzed_time.py:artifact_event_drops`), and kept events
keep their labels and `event_id`. A stop's `immobility_duration_s` is its
span less the excluded seconds in it, so it is no longer
`stop_end - stop_start`.

Inputs use the mask itself, not excluded time: the decoders' missing bins,
the SWR detectors' normalization, and the ripple-power covariate
(`SWR_zscore`, the Kay consensus over the tetrodes rule R-T keeps). With no
artifact run configured, the rule changes nothing.

Event-level `is_swr` means strict positive-duration overlap, not the old
inclusive `any SWR_event > 0`. (The stop-level `is_swr_stop` flag in
`build_stop_table` deliberately still uses the inclusive per-timebin rule —
the two flags do not share a convention.) Because of that dual convention
the stop-level `n_SWR`/`n_MUA` totals still differ slightly from the
bin/onset counts, so the count must **not** be cross-substituted between
the stop-level and bin-level tables — see
[docs/known_issues/swr_mua_count_conventions.md](known_issues/swr_mua_count_conventions.md).
The previously recorded Δ82/Δ250 magnitudes predate the unified speed
gating and **must be re-derived** before being cited.

The replay-content `build_event_table` in
`analysis/event_tables/event_table.py` builds on
top of this. The classified columns are merged in on `event_id`
(`_merge_classified_event_facts`). Event timing is derived once, by the
classified pass: its `event_start` / `event_end` / `event_duration` /
`event_midpoint_time` are renamed to the canonical `event_start_s` /
`event_end_s` / `event_duration_s` / `event_midpoint_s` and merged in; the
builder pass does not recompute them. The shipped table carries only the
`event_*_s` names. The old `label_event_*` spellings survive solely in
`tables/covariate_registry.py:LEGACY_COLUMN_NAMES`, the deny-list that
`assert_canonical_vocabulary` uses to reject them.

An event's `event_id` is a hash of its session (animal, date, epoch) and the
time of its first sample on the decode grid, read by its exact bits
(`tables/event_ids.py:hash_event_id`); it is not a hash of its label. A ContFrag
event's id (an SWR or MUA event, `contfrag/tables.py:_hash_contfrag_event_id`) is
made the same way, with its event source and brain area mixed in. A label is
the event's place in its epoch's numbering, so changing the event rule or the
eligible cohort renumbers labels, but an event keeps its `event_id`, and an id
made under one rule is never the id of another event under another. Until
2026-11-30 the id was a hash of the label, so a renumbering gave a kept event the
old id of another one. `event_table`, `event_arm_table`, `event_sequence_table`,
`stop_table`, and the qvals/stop joins are still regenerated as one atomic set,
because dropped and added events change every table; a stored per-event output
made before 2026-11-30 matches no current `event_id`.

**One well-visit label, one selection.** A well visit runs from the animal's first
nose-poke in at a reward well to its final poke-out there. Every event and every
stop carries `visit_context` (`analysis/event_tables/visit_context.py`; the values
and the two 10 cm radii are in `analysis/constants.py`): `in_visit` exactly when
`occupancy_state == "at_well"`, and otherwise where the window lies (across a visit
boundary, still next to the well just left, on the track, before the first visit).
The event, event × arm, event × patch and stop tables carry it, the non-local tables
and the ContFrag tables (SWR and MUA events) alike, with the visit's id and the times
since the last poke-out and until the next poke-in; the table contract
(`table_contracts.require_visit_context_labels`) refuses a table without it. No row
is dropped for its label: the analyses read the events and stops that start inside a well
visit (`in_visit` and `spans_visit_end`, `analysis/constants.py:STARTS_IN_WELL_VISIT`;
an event belongs to the time when it starts, and the rate and the content models
analyze the same events), selected by
`analysis/event_definition/cohort_selection.py:select_visit_context`, whose default
is that subset, and `count_visit_context` gives the rows kept and dropped per label.
Do not re-implement the filter. At the stop grain the label is about the whole stop:
most `mixed` stops start inside a visit and run past its final poke-out
(`spans_visit_end`): the default selection keeps them, and selecting stops by
`in_visit` alone would drop their in-visit seconds. An event or a stop that starts
inside a visit and crosses its final poke-out takes the visit's well as its current
arm, patch and `is_stay` (`visit_context.assign_visit_current_arm`), in every table.

A quantity summed over time (seconds, SWRs, per-bin scores) is restricted to the
visits with `analysis/event_definition/well_visits.py:in_well_visit` on its own time
grid: a time is inside a visit from the first poke-in (included) to the final poke-out
(not included), the per-sample rule the labels summarize. The decoder-validation values
and figure (the Local-state decoding error, the calibration of error against Local
probability, the moving state fractions; `scripts/decoding/measure_decoder_quality.py`,
`scripts/figures/generate_supp_decoder_validation.py`) are over all analyzed time on
purpose, because they test the place-field fit, not the events at the wells (the lead's
decision, 2026-11-22); only the immobile state fractions cited beside Figure 2a are inside
the visits. An epoch's visits are read
from the session cache only, by `analysis/event_tables/prepare_data.py:well_visit_times`
(a missing or off-contract entry is refused: nothing is fetched from Spyglass or
written; a script loads the visits and passes the arrays or the mask down), and where
the event table and the visits meet (the events summary, Figure 2) every event's label
must agree with its start (`cohort_selection.check_visit_context_starts`). An SWR, or
another detector's event, counts when its first sample is inside a visit. A stored
table made over every event is read over the selected ones with
`cohort_selection.select_events_in` (every row of a selected `event_id`), and an
output re-run over the subset records `cohort_selection.ANALYZED_SUBSET` as its
`subset`; an output whose content depends on the visits also records one digest of the
session-cache entries it read (`prepare_data.session_cache_record`). The readers check
both (`cohort_selection.subset_staleness`, `prepare_data.time_mask_staleness`;
[figure-pipeline.md](figure-pipeline.md)).

### Spatial Variables

Position is tracked in multiple coordinate systems:

- **Raw position**: `head_position_x`, `head_position_y` (2D Cartesian)
- **Projected position**: `projected_x_position`, `projected_y_position` (projected onto track graph)
- **Linear position**: `linear_position` (1D along track)
- **Track segment ID**: Which edge of the graph the animal is on

Task-relevant derived variables:

- `path_progress`: 0-1 normalized progress along current trial path
- `dist_to_goal`: Distance remaining to goal well
- `time_to_goal`: Time elapsed since trial start
- `turn_direction`: Sequence of left/right turns in trial (e.g., "left-right-left")

## Common Data Analysis Patterns

### Replay event-rate models (two families)

Two parallel families estimate replay event *rate* (how often events occur):
**Family A** (`MODEL_PER_STOP_RATE`, per-stop Poisson with a `log(immobility)`
offset — the literature-comparable layer) and **Family B**
(`MODEL_PER_BIN_RATE`, the per-bin conditional-intensity ladder with a spline
time course + reward kernel + self-history — the confound-free layer). Family B
is fit on at-risk bins only (a bin inside an ongoing event of the outcome's
detector is dropped, self-history counted from event ends), so its rates are
the rate at which events start while none is ongoing; Family A's are events per
second of stop. See
[docs/rate_models.md](rate_models.md) for which family to cite for what,
the M0–M9 ladder, and the point-process model-checking. Runners:
`scripts/replay_models/rate/fit_per_stop_rate_models.py`, `scripts/replay_models/rate/fit_per_bin_rate_models.py`;
plotter: `scripts/replay_models/rate/plot_per_bin_rate_models.py`.

### Loading data for a session

```python
from continuum_swr_replay.data_loaders import load_data, get_epoch_info

# Get all available epochs
epoch_info = get_epoch_info()

# Load data for specific session
data = load_data(
    nwb_file_name="chimi20200212_.nwb",
    epoch_name="02_r1",
    ripple_detector_name="Kay"
)

# Access different data types
position_info = data["position_info"]  # pd.DataFrame, time-indexed
spike_times = data["spike_times"]  # dict[brain_area] -> list[np.ndarray]
ripple_times = data["ripple_times"]  # pd.DataFrame with start/end times
trials = data["trials"]  # pd.DataFrame of trial metadata
task_variables = data["task_variables"]  # pd.DataFrame, time-indexed
```

### Working with spike data

```python
# HPC spikes include waveform features
hpc_spike_times = data["spike_times"]["HPC"]
hpc_waveform_features = data["spike_waveform_features"]["HPC"]

# Iterate over tetrodes/sort groups
for tetrode_idx, (times, features) in enumerate(zip(hpc_spike_times, hpc_waveform_features)):
    # times: np.ndarray of spike times in seconds
    # features: np.ndarray of shape (n_spikes, n_features)
    pass

# PFC spikes (sorted units)
if "mPFC" in data["spike_times"]:
    mpfc_spike_times = data["spike_times"]["mPFC"]
    # List of arrays, one per unit
```

### Time alignment

All data is time-aligned and can be indexed/sliced consistently:

```python
# All time-indexed DataFrames use seconds as the index
trial = data["trials"].iloc[0]
trial_position = data["position_info"].loc[trial.movement_start_time:trial.end_time]
trial_task_vars = data["task_variables"].loc[trial.movement_start_time:trial.end_time]
```

## Dependencies and JAX

This project uses **JAX** for machine learning. The base install is
**CPU-only** so the package builds on every platform (including
macOS arm64, where `jax-cuda12-plugin` has no wheel).

- Default: `pip install` / `uv sync` resolves plain `jax`.
- GPU: the `cuda` extra adds `jax-cuda12-plugin` (the CUDA build of JAX), and
  the `gpu` extra adds it with `dask-cuda` and `cuda-bindings`, which the
  decoders' GPU cluster needs: ``uv sync --frozen --inexact --extra gpu``.
  Linux-only; `uv.lock` locks both extras.
- Consider using GPU-aware code when implementing new analyses.
- Dask is available for parallel processing across CPU cores.

## Animal and Session Information

The dataset includes recordings from 5 animals. Each NWB file can contain multiple epochs (e.g., `02_r1`, `04_r2`, `06_r3`). The cohort is the epoch register's analyzed epochs (`data_loaders/epoch_register.csv`, read by `analyzed_epochs()`); `docs/epoch_register.md` gives each excluded epoch's reason. The register analyzes 242 epochs in 45 NWB files; the table counts those, and its dates are
the recording days of the analyzed epochs (`tests/repository/test_documented_values.py` checks both).

| Animal | NWB Files | Epochs | Dates |
|--------|-----------|--------|-------|
| chimi | 14 | 46 | Feb 2020 |
| j16 | 8 | 58 | Jul 2021 |
| peanut | 6 | 44 | Nov-Dec 2020 |
| senor | 10 | 49 | Oct-Nov 2020 |
| wilbur | 7 | 45 | Mar-Apr 2021 |

See `NWB_FILES` in `data_loaders/constants.py` for the complete file list.

## Running Decoding Analysis

How to run the decoders, their settings and their outputs are in
[reproduce.md](reproduce.md#decoding).

## Reported numbers

Every number the project reports is read from a summary file, `paper/reported/<summary>.json`, named for
what it holds: `survey`, `detection`, `events`, `behavior`, `mpfc` (`scripts/reported/summarize.py`, then
`scripts/reported/emit_reported_values.py`). The survey summary holds the literature numbers the
introduction quotes, computed from the replay-study survey of Supplementary Table S1
(`analysis/literature_survey.py`, built by `continuum_swr_replay.reported.survey`); it needs no lab data.

Which question each value answers, and which figure shows it, is written once, in the question list
(`src/continuum_swr_replay/reported/questions.py`). It organizes the writing by part: a question need
not have a figure. A question's id is its place in the outline (`2d.2`: section 2d, its second question).
Each builder declares its values' tags in one table (`TAGS`), and a summary whose values name a question
or figure the list does not know is not written; a summary written before the list changed is still
emitted, and its mis-tagged values are listed in `paper/reported/questions.md` until it is rebuilt. `make reported-values` writes that file: every
question in the paper's outline, with the values that answer it, their macros, and the values by figure.

Each value records the builder function that made it (`function`; "Builder function" in `questions.md`),
so a macro leads to its code in two steps: `\EventsRippleMedianNonSwr` is made in `brain_state_values` of
`reported/events/signals.py`, which reads it from the `analysis/` function that computes it
(`event_statistics.event_signal_statistics`). The last section of `questions.md` takes the second step for
every builder function: the `analysis/` functions it calls, read from the builders' source
(`reported/builder_calls.py`). A builder makes its values through
`reported.values.value_factory`, which is given that function. Whether the manuscript cites a value is not recorded anywhere: it is read from the macros
`paper/main.tex` and the other `.tex` files under `paper/` use. `make reported-values` prints how many
values are cited, and `make release-check` fails when a cited value is pending.

A summary in `paper/reported/` is built from committed files: `summarize.py` writes nothing there when a
file of the checkout that the build used (its code, the package's data files, an input the repository
tracks, `uv.lock`) differs from the commit; `--output-dir` elsewhere makes a trial build. Each summary
records those files, so `make release-check` can say when one has changed since. It also fails when
`paper/reported_values.tex` is not what the summaries give.

A summary to commit is built with `$CSR_PROCESSED_DATA_DIR` unset, from a checkout whose
`Processed-Data` is the data folder or a link to it (a side worktree links to the main checkout's; the
link is never committed). Each value records its input files relative to the repository only when they
lie under it, so a build with the variable set to another folder records that machine's absolute paths.
Set the variable for runners, figure renders and trial builds with `--output-dir`. When a merge changes
a file a summary records, the branch rebuilds that summary and passes `make release-check` before the
merge: CI does not run the check.

A builder names and describes values; it does not compute them. The statistics are functions in
`analysis/`, each returning named numbers (a dict, or a table with one row per group), tested there on
tables small enough to check by hand, so that a figure showing a statistic calls the function the text's
number comes from. The statistics that know nothing of the task are in `analysis/shared_statistics.py`: the
signed-rank p (NaN below six non-zero differences), the Benjamini-Hochberg correction (a missing p is
left out of the family), the animal-balanced summary over sessions, the nested bootstrap (animals, then
their sessions, then the units or events of each session) behind every interval, and the interval itself:
the estimate plus or minus t(0.975, A - 1) sqrt(A / (A - 1)) times the draws' standard deviation over the A
animals, because the draws' percentiles under-cover with five animals; every other module calls those.
An animal or a session drawn twice is two members of the replicate, each resampled on its own: a statistic
with a median, or with a level that is not resampled (the recording day), inside an animal or a session
takes it once for each copy (`nested_bootstrap_copies`). A statistic of how often each row is drawn, or a
mean of means with every level resampled, is the same with the copies' counts added
(`nested_bootstrap_draws`).
Each builder's statistics:

- survey: `analysis/literature_survey.py` (the builder reads the survey's cells into numbers and trigger
  sets; the modes, ranges and shares are computed there);
- events: `analysis/event_properties/event_statistics.py`, `analysis/event_properties/content_along_arms.py`
  (where content sits on the track), `analysis/decode_quality/quality_metrics.py` (the
  decoder's accuracy, state fractions and calibration), `analysis/detector_comparison/nonlocal_comparison.py`,
  and in `analysis/event_evidence/`: `restriction_totals.py` and `restriction_windows.py` (the three
  restriction decoders over immobile time and over event windows), `heldout_events.py` (the events
  detected from the held-out decode and how they agree with the canonical ones), `tetrode_holdout.py`
  (the held-out tetrode score), `participation.py` and `likelihood_advantage.py`;
- mpfc: `analysis/pfc/population_statistics.py`, `analysis/pfc/timing.py`, and
  `analysis/pfc/marked_family_statistics.py` (through the marked-family summary
  `scripts/pfc/summarize_pfc_marked_family.py` writes);
- detection: `analysis/detection/memoryless_sequence/sweep_statistics.py` (the replay sweep),
  `controls_statistics.py` (the controls), `recording_statistics.py` and `event_table.py`, and
  `analysis/detector_comparison/heldout_statistics.py` (the held-out check on simulated data);
- behavior: `analysis/replay_models/coefficient_statistics.py` (a per-session fit summarized over sessions and
  animals; the other modules build on it), `rate/rate_fit_statistics.py`, `rate/stop_statistics.py`,
  `content/content_statistics.py`, `content/estimator_comparison.py` (the three content estimators
  compared), `coupling/swr_power.py` (the per-event ripple-power fit and its statistics),
  `rate/history_kernel_statistics.py`, and the stay/leave summaries in `choice/stay_leave.py`.

A builder may count the size of an input it reads (its epochs, its animals) and copy a statistic a file
already holds. Figure 5 and the `scripts/pfc/` reports call these functions; the scripts and figures that
still compute a reported statistic themselves are listed in `TODO.md`.

- When stating a result number — in a doc, a caption or a chat reply — read it from a summary file and
  name the file and the key. If the number is in no summary, say it is not computed; do not compute it
  inline or quote it from memory.
- In a doc, write a reported number inside a marker, `<!--v:<summary>.key-->…<!--/v-->`, and let the
  emitter fill it. Rounding happens only in `continuum_swr_replay.reported.formatting`.
- A value with a `pending` note is not quoted as a finding. A value read from an output that records
  other tables than the current ones (a stale fit, a stale per-event measure) is kept and marked pending
  with the reason, and `make release-check` fails when the manuscript cites a pending value. A builder
  refuses to build when an input cannot give the value at all: it does not cover the cohort (an epoch,
  an event or a unit has no row), it is an older design, or its record cannot be read. Not every input
  records the tables it was made from; those have no staleness check
  (`docs/known_issues/reported_statistics_choices.md`, entry A3).
- A number quoted from a cited paper (for example, another study's share of replays) is not a result
  of this project and has no summary key: write it as text beside its citation. A number this project
  computes, even from published sources (the survey summary's literature numbers), is a reported number.

## Important Conventions

1. **Time units**: Always in seconds (never milliseconds)
2. **Epoch naming**: Format is `"{epoch_number}_r{replicate}"` (e.g., "02_r1")
3. **Epoch identifiers**: `{animal}{date}_{epoch}_{brain_area}` (e.g., "chimi20200212_02_r1_HPC"), built and parsed only by `decoding/identifiers.py`
4. **Brain area names**: Use "HPC", "mPFC", "OFC" (exact capitalization matters)
5. **Interval naming**: Spyglass uses " noPrePostTrialTimes" suffix for trimmed intervals
6. **Track graph**: NetworkX graph of 10 nodes, where nodes 0–5 are wells (6–8 patch junctions, 9 the center) and edges are track segments
7. **Index/time alignment**: Use `.loc[start:end]` for time-based slicing, not `.iloc`
8. **Data roots**: every root is read at call time from `$CSR_PROCESSED_DATA_DIR` through `paths`. In tests that variable is the one patch point (the `processed_data_root` fixture); the suite starts with a sentinel root that cannot be read or written
9. **AIC and BIC differences**: the child rung's minus the parent rung's, within session; negative means the child is better (`analysis/replay_models/coefficient_statistics.aic_difference_statistics`, `analysis/replay_models/content/model_comparison.compare_nested_models`). Both compare a session only when its two fits can be compared (`analysis/replay_models/fit_comparability.why_not_comparable`: the same numbers of events, bins and stops, the same clock and stop cohort, likelihoods on the same constants). Likelihood-ratio statistics and held-out gains keep their own signs
10. **Panel letters**: in a multi-panel figure, the letters of panels that share a row sit at one height, their bottom edge 1 pt above the highest of those panels' drawn tops, and the letters of panels that share a column sit at one left edge, 2 pt left of the leftmost of those panels' drawn extents (`panel_layout.LETTER_GAP_PT`, `LETTER_LEFT_PT`, the same in every figure); a letter stays on the page (its top no higher than the figure's top, its left edge no further left than the figure's left edge); a panel alone in its row or column is placed by itself; a figure may name which part of a panel sets its row's letter height (Figure 2 does for panel a's decode and for the legend above panel g). `place_letters` (`visualization/panel_layout.py`) does this from a row and column layout of the letters, for every lettered figure
11. **Supplementary figures**: each supplementary figure is the supplement of one main figure and is named for it: Figure 2's is drawn by `scripts/figures/generate_supp_figure02.py` into `paper/figures/supp_figure02/`, and its id in `reported/questions.py` is `S2` (a panel `S2b`). A new supplementary result is added as panels to the supplement of the main figure it supports; no supplementary figure stands alone.

## Notes on Data Quality

- Not all sessions have recordings from all brain areas (check keys in `spike_times` dict)
- Coincident spike detection removes likely artifacts (>33% of tetrodes firing within 40μs)
- Position data uses DLC tracking when available, falls back to older tracking methods
- Some sessions may lack certain interval types or brain areas: the loaders count rows and skip the step when there are none, and an absent area raises `spikes.AreaNotRecordedError`, which `get_spike_data` skips
- Check for empty spike data before running decoding (`if not data["spike_times"]`)
- Artifacts: one detector (`analysis/detection/artifacts/`, run `paths.py:ARTIFACT_INTERVALS_RUN`) masks sustained ripple-band noise (S blocks), step artifacts and synchronous spike lines; see `docs/design/2026-10-09-artifact-detection.md`. An epoch with an S block is left out whole (epoch register reason `SUSTAINED_NOISE`).
