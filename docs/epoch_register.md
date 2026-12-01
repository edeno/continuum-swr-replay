# Epoch register

**Status:** canonical, 2026-10-05. **Module:**
`src/continuum_swr_replay/data_loaders/epoch_register.py`. **Register:**
`src/continuum_swr_replay/data_loaders/epoch_register.csv`.

One register says which run epochs the project analyses and why every other one is
not. Every stage that enumerates epochs reads it, and the refresh audit checks every
artifact against it. It replaces the skip lists each stage used to keep (such as the
SWR runner's `KNOWN_NO_INPUT_EPOCHS`) and the exclusion notes in the `NWB_FILES`
docstring.

The register has one row per `(nwb_file_name, epoch)`: its `status`, its `reason`
(empty for an analyzed epoch), its `evidence` and its `first_exposure` flag. An `epoch` of `*` covers every
epoch of a session none of whose run epochs is known (no NWB file, or no run epoch
in it). It was generated once, on 2026-10-05, from the exclusion audit (557 rows:
553 run epochs and 4 sessions with none) and the populate plan. Their working files
were scratch analyses and are not in the repository; each register row's `evidence`
carries what they found for that epoch. It is hand-maintained from then on.

**This doc is partly generated.** The rule, the reason codes, the counts and the
table of excluded and pending epochs sit between `<!-- BEGIN GENERATED -->` and
`<!-- END GENERATED -->` markers. They are rewritten from the module and the CSV by:

```bash
uv run python scripts/checks/write_epoch_register_doc.py           # rewrite them
uv run python scripts/checks/write_epoch_register_doc.py --check   # fail if stale
```

The rest is hand-written. `tests/scripts/checks/test_epoch_register_doc.py` fails when the
doc drifts from the register.

## The rule

<!-- BEGIN GENERATED: rule -->
> An epoch is analyzed if and only if it is a run epoch (`^[0-9]+_r[0-9]+$`) of a
> regular spatial-bandit session in Spyglass that is not the animal's first-exposure
> session, with parsed trials (`noPrePostTrialTimes`), and every decode input
> resolves to exactly one row: position map, position info and linearization, ripple
> band, CA1 ripple times, HPC marks; and the artifact run finds no S block in the
> epoch. Every other run epoch of a project session is excluded with exactly one
> enumerated reason code and its evidence, in one register that every stage reads
> and the audit checks.
<!-- END GENERATED: rule -->

When several reasons hold for one epoch, the register records the first in the
rule's order: no data (`NO_NWB`, `NO_RUN_EPOCH`), then the task (`DEPLETION_TASK`,
`FIRST_EXPOSURE`), then Spyglass (`NOT_INGESTED`, `NO_TRIAL_INTERVALS`), then the decode inputs
(`PENDING_POPULATE`, `MISSING_INPUT`), then the artifact run (`SUSTAINED_NOISE`).
The evidence names the others. For example,
chimi20200303, chimi20200307, peanut20201207 and senor20201119 are depletion
sessions whose trial parsing is also incomplete: they are `DEPLETION_TASK`, so
`NO_TRIAL_INTERVALS` holds for 8 of the 12 sessions with incomplete trial parsing.
peanut20201124 02_r1, peanut's first-exposure epoch, has no parsed trials either: it
is `FIRST_EXPOSURE`, and the session's other epochs are `NO_TRIAL_INTERVALS`.
An epoch the artifact run has read is populated, so `PENDING_POPULATE` no longer
holds for it.

wilbur20210416 is not a depletion session. Its raw NWB describes it as "Spatial
bandit task (regular) - after depletion". It was never ingested, so it is
`NOT_INGESTED`, like wilbur20210401. That one is a regular session Spyglass ingested
only in part, and its re-ingestion is blocked.

An animal's first-exposure session is its first spatial-bandit run session: p(R) of
1 at all six ports for 100 trials, then 0.5 at all six for the next 100 (Comrie et
al. 2024, bioRxiv, doi:10.1101/2024.09.23.613567, Methods). The register's
`first_exposure` column marks it, one epoch per animal
(`epoch_register.first_exposure_epochs()` reads it); each marked row's evidence says
what showed it. Every marked epoch is excluded for `FIRST_EXPOSURE`, and only a
marked epoch has that reason: the task has no bandit structure there, and the paper
analyzes one cohort throughout (project lead, 2026-12-01). The epochs of the same
day after it (j16's 20210706 04_r2 to 12_r6) are analyzed. wilbur20210326 is still
listed by `get_epoch_info` through `FIRST_EXPOSURE_DESCRIPTIONS` in
`data_loaders/constants.py` (its session description, "Spatial bandit task (regular)
- exploration session", needs the allowlist); the register excludes its one epoch.

## Statuses

| status | meaning |
|---|---|
| analyzed | In the cohort: every stage processes the epoch. |
| pending | Not yet analyzed; its reason is `PENDING_POPULATE`. Only a `--pending-only` run of the decoders, the SWR runner or the Widloski runner processes it. |
| excluded | Never analyzed, for its reason. |

## Reason codes

<!-- BEGIN GENERATED: reason-codes -->
| code | status | definition |
|---|---|---|
| `NO_NWB` | excluded | No NWB file in either raw store and no Spyglass entry: there are no data. |
| `NO_RUN_EPOCH` | excluded | The session's NWB file holds no run epoch. |
| `DEPLETION_TASK` | excluded | A depletion session: a decaying reward schedule, a task variant, not the regular spatial bandit. |
| `FIRST_EXPOSURE` | excluded | The animal's first-exposure session: every port pays with certainty for 100 trials, then with probability 0.5 for 100, so the task has no bandit structure; left out of the paper's cohort (project lead, 2026-12-01). |
| `NOT_INGESTED` | excluded | The session is not (fully) ingested in Spyglass. |
| `NO_TRIAL_INTERVALS` | excluded | Trial parsing failed: the epoch has no `noPrePostTrialTimes` interval. |
| `PENDING_POPULATE` | pending | A decode input is missing from Spyglass and a planned populate adds it; analyzed once its decodes exist and its entry is updated. |
| `MISSING_INPUT` | excluded | A decode input is missing from Spyglass and no fix is planned. |
| `SUSTAINED_NOISE` | excluded | The artifact run finds an S block (sustained ripple-band noise) in the epoch. That noise's effect on the decode outside the mask could not be bounded, so the whole epoch is left out (project lead, 2026-10-10). |
<!-- END GENERATED: reason-codes -->

## Counts

<!-- BEGIN GENERATED: counts -->
| status | reason | entries |
|---|---|---|
| analyzed | — | 238 |
| excluded | `NO_NWB` | 3 |
| excluded | `NO_RUN_EPOCH` | 1 |
| excluded | `DEPLETION_TASK` | 238 |
| excluded | `FIRST_EXPOSURE` | 5 |
| excluded | `NOT_INGESTED` | 15 |
| excluded | `NO_TRIAL_INTERVALS` | 41 |
| excluded | `MISSING_INPUT` | 3 |
| excluded | `SUSTAINED_NOISE` | 13 |
| **total** | | **557** |

An entry is one run epoch, except the 4 session-wide `*` entries of sessions with no known run epoch: 553 run epochs and 4 session-wide entries in all.

| animal | analyzed | pending |
|---|---|---|
| chimi | 45 | 0 |
| j16 | 57 | 0 |
| peanut | 44 | 0 |
| senor | 48 | 0 |
| wilbur | 44 | 0 |
| **all** | **238** | **0** |
<!-- END GENERATED: counts -->

Of the 91 `NWB_FILES`, 46 are depletion sessions. The other 45 hold every analyzed
and pending epoch: 44 regular sessions and wilbur20210326. The other 18 sessions in
the register are not in `NWB_FILES`.

## How each stage reads it

`analyzed_epochs()` returns `get_epoch_info()`'s rows whose register status is
`analyzed`. `pending_epochs()` returns the `pending` ones alone. `epochs_to_run`
picks one of the two, by a stage's `--pending-only` flag.

Each raises `EpochRegisterError` when `get_epoch_info()` and the register disagree:

- `get_epoch_info()` lists an epoch the register does not;
- `get_epoch_info()` does not list an epoch of the requested status (or, with
  `include_sustained_noise`, a `SUSTAINED_NOISE` epoch).

`pending_epochs()` also raises when the register holds no pending epoch.

The cohort is pinned in the register, not in Spyglass. A populate makes a pending
epoch decodable, and so lists it in `get_epoch_info()`. The epoch is analyzed only
once its decodes exist and its entry is changed to `analyzed`.

| stage | reads |
|---|---|
| NonLocal and ContFrag decoders (`runs.batch.run_batch`) | `epochs_to_run(args.pending_only)`. `--pending-only` refuses the canonical `Processed-Data` folder as `--save_dir`. |
| artifact runner (`run_artifact_detection.py`) | `analyzed_epochs(include_pending=..., include_sustained_noise=True)`: the analyzed epochs, the pending ones with `--include-pending`, and always the `SUSTAINED_NOISE` ones, so that a new run re-tests them. `--pending-only` runs the pending ones alone. |
| SWR runner (`run_swr_detection.py`) | `epochs_to_run(args.pending_only)`; no skip list of its own |
| Widloski runner (`run_memoryless_detection.py`, `--all` / `--animal`) | `epochs_to_run(args.pending_only)`. An epoch it selects with no decode under `--root` is run and recorded as failed. A decode of any other epoch is left out and recorded as skipped. `--epoch-id` runs what it names. |
| replay table builders (`scripts/tables/_table_runner.find_sessions`, used by `prepare_replay_content_data.py`, `build_timebin_tables.py`) | `analyzed_epochs()`; an analyzed epoch with no decode stops the build |
| ContFrag table builders (`_table_runner.find_contfrag_sessions`, used by `prepare_contfrag_replay_content_data.py`, `refresh_contfrag_behavioral_covariates.py`) | `analyzed_epochs()`; for HPC an analyzed epoch with no decode stops the build |
| PFC runner (`run_pfc_analysis_bandit.py`) | `analyzed_epochs()`, then the PFC-level condition below |
| HPC raw stats (`scripts/checks/compute_hpc_raw_stats.py`) | `analyzed_epochs()` |
| decode-folder readers (see below) | `analyzed_decode_files()`, from the register alone |

The decode-folder readers read decode files rather than Spyglass:

- `load_data_over_time` and `load_contfrag_data_over_time` (`analysis/detection/nonlocal_events.py` and
  `analysis/contfrag/data_aggregation.py`), used by Figures 2 and 3 and the decoder
  validation supplement;
- `run_state_evidence.py`;
- `run_quality_metrics.py`;
- `analyze_content_occupancy.py`;
- `analyze_event_spike_evidence.py`.

They take `analyzed_decode_files(directory, suffix)`, which names the analyzed
epochs' files instead of globbing, so a decode of any other epoch in the folder is
never read. The two loaders also require every analyzed epoch's
file. The helper reads only the register, not the database.

`scripts/figures/generate_event_gallery.py` still globs the decode folder. It relies on
the canonical folder holding only analyzed epochs' decodes, which the audit's
`decode_folder` check enforces.

`scripts/pfc/measure_pfc_null_geometry.py` globs the PFC runner's `*_mPFC_modulation.pkl`
bundles, not the decode folder, so the `decode_folder` check does not cover it. It relies
on the PFC runner, which writes bundles only for the analyzed PFC cohort (see "PFC
subset"). No check removes a bundle left in that folder from an earlier cohort.

`scripts/checks/check_data_availability.py` still reads `get_epoch_info()` itself. It
diagnoses which inputs load for every epoch Spyglass lists, pending ones included.

The audit runs these checks on the register:

- `epoch_sets`: every artifact holds exactly the analyzed epochs. An absence passes
  only with a reason under `--exceptions`. An epoch an artifact holds but the
  register does not analyze fails, named with its status and reason. So does any
  unregistered epoch. One exception: the SWR and Widloski run manifests may hold
  epochs excluded for `SUSTAINED_NOISE`, which those runs processed before the
  ruling; they are listed under `held_sustained_noise`, not failed.
- `decode_folder`: the decode folder (`--root`) holds HPC NonLocal and ContFrag
  decode files only of analyzed epochs. A file of a pending, excluded or unregistered
  epoch fails, even one of a partly saved decode.
- `epochs_registered`: every epoch `get_epoch_info()` lists is registered, and every
  analyzed epoch is listed.
- `pending_epochs`: lists the pending epochs and their evidence, which
  `not_checked` names.
- `sustained_noise`: among the analyzed, pending and `SUSTAINED_NOISE` epochs, those
  with at least one S core in the configured artifact run
  (`swr_source.artifact_intervals_dir()`) are exactly the `SUSTAINED_NOISE` ones. An
  S epoch the register does not exclude for it fails, and so does a `SUSTAINED_NOISE`
  epoch the run gives no S core, or an epoch whose cores the run cannot serve.

## Adding the pending epochs

1. The Spyglass populates (the controller's, from the populate plan).
2. Decode the pending epochs alone, into a staging folder, with both decoders:
   `run_decoding_bandit.py --pending-only --save_dir <staging>`, and the same for
   `run_decoding_contfrag.py`. The decoders refuse `--pending-only` into the
   canonical folder, so no reader sees a pending decode there.
3. Run the SWR runner with `--pending-only`. Run the Widloski runner with
   `--all --pending-only --root <staging>`. Under a run id whose settings match the
   main run's, each adds only the pending epochs to that run's manifest.

   From here until step 4, the audit's `epoch_sets` check reports the pending epochs
   in the SWR and Widloski manifests as epochs the register does not analyze. That is
   expected. It clears when step 4 sets their entries to `analyzed`.
4. Check the staged decodes. Then move them into the canonical folder in the same
   change that sets their entries to `analyzed`, with an empty reason. In that
   change, regenerate this doc with `scripts/checks/write_epoch_register_doc.py`.
5. Rebuild the tables and rerun the PFC runner and the audit. These read only
   analyzed epochs, so they now include the new ones.

## PFC subset

The PFC cohort is the analyzed epochs whose session has curated cortical spike
sorting (`CuratedSpikeSorting`, mountainsort4). An analyzed epoch without that
sorting is left out of the PFC analysis at the PFC level. It is not an epoch
exclusion and has no register entry.

The PFC runner writes this out to `pfc_cohort_<brain_area>.json` in its output
folder, holding:

- the analyzed and PFC cohort counts;
- the epochs it ran;
- each left-out epoch with that reason.

`ran` is per writer. Each invocation overwrites the file when it starts, with its own
sessions. A batch split across parallel partitions (`--sessions`) leaves the last
partition's share only. The union is the bundles on disk. The counts and `left_out`
are the same whichever partition writes last.

The mPFC and OFC ContFrag builds have their own cohort rule: an analyzed epoch
with no decode for the area is outside that area's cohort. That rule is not
recorded.

## Changing the register

- **A populate succeeds.** Follow "Adding the pending epochs".
- **A planned populate fails.** Change the entry to `excluded` / `MISSING_INPUT`,
  with the failure as evidence, and regenerate this doc.
- **A new session or epoch appears in Spyglass.** `analyzed_epochs()` raises until
  it is registered.
- **The configured artifact run changes.** Make the new run with
  `--include-pending`. The artifact runner always adds the `SUSTAINED_NOISE` epochs, so
  the run covers every epoch the check reads. An analyzed or pending epoch in which it
  finds an S block becomes `excluded` / `SUSTAINED_NOISE`, with the run's evidence.
  A `SUSTAINED_NOISE` epoch in which it finds none goes back to the lead. The audit's
  `sustained_noise` check fails until the register and the run agree.

`read_register` refuses a malformed file:

- an epoch registered twice;
- a session-wide `*` entry beside epoch entries;
- an unknown status or reason;
- a reason that does not match its status;
- an unanalyzed entry without evidence.

## Excluded and pending epochs

The source for the evidence is the exclusion audit and the populate plan, and for a
`SUSTAINED_NOISE` entry the artifact run (its S cores, with block bounds in seconds
after the epoch's first sample) and the re-decode preflight's S-epoch test (R11a,
2026-10-10). Two names in the evidence need a definition:

- **"populate_report.md B1-B3"** (wilbur20210401): the populate plan's three
  blockers. B1, the session is half-ingested: Spyglass holds its `Nwbfile` row and
  nothing below it, the tracked copy file is missing, and re-inserting it would delete
  a row in another member's schema and purge unused external files lab-wide. B2, its
  trial intervals come only from another lab member's schema, which this project
  cannot write. B3, the reward-model fit has no q-values for that day, and adding its
  8 epochs would take wilbur's stop coverage below the 90 % that `build_qvals_table`
  requires.
- **"R11a step 5"** (each `SUSTAINED_NOISE` epoch): does dropping the S block's
  evidence tetrodes change the decode outside the block? Each epoch was decoded with
  all tetrodes and with the evidence tetrodes dropped, with the same fitted
  transitions and encoding. Per bin, diff = P(non-local) with all tetrodes minus
  without them, averaged 1–3 s outside each block (masked bins left out); the
  baseline is the mean diff over 2-s control windows at least 30 s from every block,
  weighted by the S windows' immobile share. The excess is diff minus baseline, with a
  bootstrap 95 % CI (2,000 resamples, seed 0). FAIL means the CI lies wholly above 0.
  The evidence tetrodes are the channels whose own window ratio reaches the S core
  threshold for 2 windows inside the block, mapped to electrode groups. A dated
  measurement, not computed by a summary.

One row per session and evidence, its epochs comma-separated, `*` for a session-wide
entry. A literal `|` inside a cell is written `\|`.

<!-- BEGIN GENERATED: entries -->
| session | epochs | status | reason | evidence |
|---|---|---|---|---|
| chimi20200302_.nwb | * | excluded | `NO_NWB` | No chimi20200302*.nwb in /stelmo/nwb/raw or /nimbus/nwb/raw2, and no Spyglass Nwbfile or Session row. Whether a raw .rec exists elsewhere is unknown. |
| peanut20201126_.nwb | * | excluded | `NO_NWB` | No peanut20201126*.nwb in /stelmo/nwb/raw or /nimbus/nwb/raw2, and no Spyglass Nwbfile or Session row. Whether a raw .rec exists elsewhere is unknown. |
| senor20201108_.nwb | * | excluded | `NO_NWB` | No senor20201108*.nwb in /stelmo/nwb/raw or /nimbus/nwb/raw2, and no Spyglass Nwbfile or Session row. Whether a raw .rec exists elsewhere is unknown. |
| chimi20200301_.nwb | * | excluded | `NO_RUN_EPOCH` | The raw NWB (/stelmo/nwb/raw/chimi20200301.nwb) holds one epoch, 01_s1 (sleep), so no run epoch exists; never ingested (Spyglass Session: 0 rows). |
| chimi20200303_.nwb | 02_r1, 04_r2 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; no alison_behav.TrialsInfoByEpoch row for the epoch. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| chimi20200303_.nwb | 06_r3 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| chimi20200304_.nwb | 02_r1, 04_r2 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200305_.nwb | 02_r1, 04_r2, 06_r3 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200306_.nwb | 02_r1, 04_r2, 06_r3 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200307_.nwb | 02_r1 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| chimi20200307_.nwb | 04_r2, 06_r3 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; no alison_behav.TrialsInfoByEpoch row for the epoch. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| chimi20200308_.nwb | 02_r1, 04_r2, 06_r3 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200310_.nwb | 02_r1, 04_r2 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200311_.nwb | 02_r1, 04_r2, 06_r3, 08_r4 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200312_.nwb | 02_r1, 04_r2, 06_r3, 08_r4 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200313_.nwb | 02_r1, 04_r2, 06_r3, 08_r4 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210714_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210715_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210716_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210717_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210718_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210719_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210720_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| j1620210721_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201203_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201204_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201205_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201206_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201207_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; no alison_behav.TrialsInfoByEpoch row for the epoch. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| peanut20201208_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| peanut20201209_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201109_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201110_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201111_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201112_.nwb | 02_r1, 03_r2, 05_r3, 07_r4, 09_r5, 11_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201113_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201114_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201115_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201116_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201117_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 09_r5, 11_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201118_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201119_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; no alison_behav.TrialsInfoByEpoch row for the epoch. Also no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (trial parsing incomplete; listed as excluded since c39f0e9). |
| senor20201120_.nwb | 02_r1, 04_r2, 06_r3, 07_r4, 09_r5, 11_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| senor20201121_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210404_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. Also no CA1 RippleTimesV1 (only group sb_wilbur_ripple); decoding never attempted it. |
| wilbur20210405_.nwb | 02_r1, 04_r2, 06_r3, 10_r5, 12_r6 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210405_.nwb | 08_r4 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; no alison_behav.TrialsInfoByEpoch row for the epoch. |
| wilbur20210406_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210407_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210408_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210409_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210410_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210411_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210412_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210413_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210414_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| wilbur20210415_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `DEPLETION_TASK` | Session.session_description 'Spatial bandit task (depletion)'; alison_behav.TrialsInfoByEpoch decay_percent=80. |
| chimi20200212_.nwb | 02_r1 | excluded | `FIRST_EXPOSURE` | First-exposure session (200 trials, p(R) 100% then 50%): the StateScript log switches from contingency 0 (p(R) 1.0 at all six ports) to contingency 1 (0.5 at all six) after 100 pokes (trialThresh 100); qvals_table task_reward_probability_port_0-5 is 1.0 at all six ports for trials 0-99 and 0.5 for trials 100-199; rig file chimi_20200212_beh1_100all50all.py. |
| j1620210706_.nwb | 02_r1 | excluded | `FIRST_EXPOSURE` | First-exposure session (200 trials, p(R) 100% then 50%). |
| peanut20201124_.nwb | 02_r1 | excluded | `FIRST_EXPOSURE` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. First-exposure session (p(R) 100% then 50%): the trials were not parsed, so the schedule comes from the StateScript log, which switches from contingency 0 (p(R) 1.0 at all six ports) to contingency 1 (0.5 at all six) after 100 pokes (trialThresh 100, totalRewards 100), and the rig file peanut_20201124_beh1_100all50all.py. |
| senor20201027_.nwb | 02_r1 | excluded | `FIRST_EXPOSURE` | First-exposure session (200 trials, p(R) 100% then 50%). |
| wilbur20210326_.nwb | 03_r1 | excluded | `FIRST_EXPOSURE` | First-exposure session (200 trials, p(R) 100% then 50%): the StateScript log switches from contingency 0 (p(R) 1.0 at all six ports) to contingency 1 (0.5 at all six) after 100 pokes (trialThresh 100); qvals_table task_reward_probability_port_0-5 is 1.0 at all six ports for trials 0-99 and 0.5 for trials 100-199; rig file wilbur_20210326_beh1_100all_50all.py. |
| wilbur20210401_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6, 14_r7, 16_r8 | excluded | `NOT_INGESTED` | Partly ingested, and re-ingestion is blocked. The raw NWB (/nimbus/nwb/raw2/wilbur20210401.nwb) is a regular session with 8 run epochs, but Spyglass holds only its Nwbfile row (no Session, IntervalList or trials) and its tracked copy /stelmo/nwb/raw/wilbur20210401_.nwb is missing. Blocked: re-ingestion needs a destructive reinsert (or a hash-identical regenerated copy), Comrie's alison_behav trial parsing, and a refit of Comrie's RL model, without which wilbur's q-value coverage falls below the 90 % gate (populate_report.md B1-B3). |
| wilbur20210416_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6, 14_r7 | excluded | `NOT_INGESTED` | Never ingested (Spyglass Session: 0 rows). Its raw NWB (/stelmo/nwb/raw/wilbur20210416.nwb) session_description is 'Spatial bandit task (regular) - after depletion', the session run after the depletion block, which get_epoch_info would not admit by its description even if it were ingested. |
| chimi20200215_.nwb | 02_r1, 04_r2, 06_r3, 07_r3 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| chimi20200219_.nwb | 02_r1, 04_r2, 06_r3 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| chimi20200226_.nwb | 02_r1, 04_r2, 06_r3 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| peanut20201124_.nwb | 04_r2, 06_r3, 07_r4, 09_r5 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| peanut20201130_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6, 14_r7, 16_r8 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| senor20201029_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| senor20201031_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6, 14_r7 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| wilbur20210327_.nwb | 02_r1, 04_r2, 06_r3, 08_r4, 10_r5, 12_r6, 14_r7 | excluded | `NO_TRIAL_INTERVALS` | Trial parsing incomplete: no noPrePostTrialTimes interval for any of the session's run epochs and no alison_behav.NoPrePostTrialIntervals row for the session (experimenter-confirmed, commit c39f0e9). Session.session_description 'Spatial bandit task (regular)'. |
| senor20201104_.nwb | 06_r3, 08_r4 | excluded | `MISSING_INPUT` | LFPV1.make fails in spyglass common_interval.censor ('Interval_list must contain all timestamps') for the existing LFPSelection (populate 2026-10-09), so no LFP, ripple band or CA1 ripple times; likely why LFPV1 was never made |
| senor20201105_.nwb | 09_r4 | excluded | `MISSING_INPUT` | IntervalPositionInfo head_position spatial series empty for 'pos 8 valid times' (IntervalLinearizedPosition.make fails, populate 2026-10-09); also no CA1 RippleTimesV1 |
| peanut20201128_.nwb | 08_r4 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 5.0-7.0 s (core 2.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 1 19. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.000 [95 % CI -0.000, +0.000], PASS. Was PENDING_POPULATE: populated and decoded in R11 (--pending-only) before the ruling. |
| senor20201101_.nwb | 14_r7 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 84.0-112.0 s (core 28.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.015 [95 % CI -0.131, +0.186], PASS. |
| senor20201101_.nwb | 16_r8 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 632.2-636.2 s (core 4.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.107 [95 % CI -0.052, +0.315], PASS. |
| senor20201102_.nwb | 06_r3 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 836.0-840.0 s (core 4.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.032 [95 % CI -0.018, +0.122], PASS. |
| senor20201102_.nwb | 08_r4 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 805.0-809.0 s (core 4.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.022 [95 % CI -0.020, +0.068], PASS. Was PENDING_POPULATE: populated and decoded in R11 (--pending-only) before the ruling. |
| senor20201102_.nwb | 16_r8 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 232.0-238.0 s (core 6.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.025 [95 % CI -0.020, +0.074], PASS. |
| senor20201103_.nwb | 10_r5 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 306.0-327.0 s (core 21.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.004 [95 % CI -0.061, +0.080], PASS. |
| senor20201103_.nwb | 14_r7 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 203.0-216.0 s (core 13.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.115 [95 % CI +0.010, +0.252], FAIL. |
| senor20201104_.nwb | 02_r1 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 1.0-3.0 s (core 2.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 21. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: -0.035 [95 % CI -0.087, +0.016], PASS. |
| senor20201105_.nwb | 06_r3 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 562.0-578.0 s (core 16.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.030 [95 % CI -0.021, +0.090], PASS. |
| senor20201106_.nwb | 04_r2 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 0.0-14.0 s (core 14.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.311 [95 % CI +0.084, +0.486], FAIL. |
| senor20201106_.nwb | 16_r8 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 1 S block, at 247.0-249.0 s (core 2.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 1 2. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.013 [95 % CI -0.003, +0.032], PASS. |
| senor20201107_.nwb | 12_r6 | excluded | `SUSTAINED_NOISE` | Artifact run fbbff144a123 finds 2 S blocks, at 1.0-30.0 s (core 29.0 s) and 398.0-421.0 s (core 23.0 s) after the epoch's first sample. Evidence tetrodes (electrode groups): 0 1 2 3 20 21 22 23. R11a step 5, excess P(non-local) 1-3 s outside the S blocks: +0.063 [95 % CI +0.018, +0.117], FAIL. |
<!-- END GENERATED: entries -->
