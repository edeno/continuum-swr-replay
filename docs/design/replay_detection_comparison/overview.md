# Replay detection method comparison — overview

Status: implemented

*Design spec, cross-cutting. Status (2026-11-14): approved; the Yu detector exists in the
`ripple_detection` package, and the memoryless sequence detector, its shuffle, its event
table and a per-epoch runner are implemented and tested in this project, and the detector
ran on all 242 analyzed epochs (run `e2331f976fd1-seed20260922`, 2026-11-14: the 5 ms step
and its own running-only encoding model; the shared-encoding control is
`e2331f976fd1-seed20260922-decoderencoding`, and the earlier 4 ms run on the decoder's
model `d0964cc76ed2-seed20260922`); its two remaining pilot
checks (null validation, two sensitivities) were dropped by the lead on 2026-10-28, so the
port stays a documented adaptation whose clusterless null was not separately validated; the inventory comparison's
accounting is implemented and tested on synthetic inventories, and its per-detector
adapters, per-epoch runner, report and examples are built and tested on simulated epochs,
and the comparison ran on all 242 analyzed epochs (run `e2331f976fd1`, on the memoryless
run above; the control's comparison is `e2331f976fd1-decoderencoding`, and the earlier
run `afeb897d850f`); the event
features are built, their smoke ran and the pilot ran on 5 epochs (run `86ed2e7fa90a`: 4 `ok`, and peanut, which failed there on a bug at its last window, re-checked `ok` under `f8a6984ae781`); the full run ran on all 242 epochs (run `e2331f976fd1`, on the comparison above, all `ok`; the earlier run `30cf1cc432e9`), and `scripts/detector_comparison/add_state_shares.py` added each event's decoder-state shares to it. The Kay, Karlsson, Yu and Zugaro SWR inventories are
computed directly from the package, on shared CA1 inputs, by
`scripts/detection/run_swr_detection.py`, which ran on every epoch in the full pipeline
refresh (R3, then R10, run `056eee0dcb5a`); Spyglass integration is the
last step. Inventory 8, Carey (the Hilbert configuration of the Carey et al. 2019 code, not the published detection), is decided (2026-10-17); its runner is built and tested, and it ran
on all 242 analyzed epochs (run `fa6537e48bcf`). That run has no theta gate and averages
the stored band over the R-T tetrodes; the runner now has the gate and one ripple channel
at the original's band (2026-11-30), and the next full rebuild runs it again.
Each spec's own header carries its status; the per-spec sections below carry the open
decisions.*

This directory holds the design for comparing replay-detection methods on our data.
This file carries the purpose, the governing rule, the scope boundary, and the
cross-cutting decisions. **Method-specific decisions and deviations live in that
method's own spec** — deliberately not pooled into one table, because a combined
register invites the cross-method blending this design forbids.

| spec | scope | status |
|---|---|---|
| [01-yu-swr-detector.md](01-yu-swr-detector.md) | SWR detector with a noise-percentile threshold (Yu et al. 2017) | package side implemented; direct project inventory produced by `scripts/detection/run_swr_detection.py`, run on every epoch in R3 and R10 (run `056eee0dcb5a`); Spyglass integration last |
| [02-memoryless-sequence.md](02-memoryless-sequence.md) | Memoryless sliding-window sequence detector (Widloski & Foster 2025) | implemented and tested, shuffle and event table included; ran on all 242 analyzed epochs (`e2331f976fd1-seed20260922`; control `e2331f976fd1-seed20260922-decoderencoding`); the pilot checks (null validation, two sensitivities) were dropped by the lead on 2026-10-28 |
| [03-inventory-comparison.md](03-inventory-comparison.md) | Nine inventories (eight detectors) → common schema → N-way overlap accounting | accounting, adapters, per-epoch runner, report and examples implemented and tested on synthetic or simulated epochs; ran on all 242 analyzed epochs (run `afeb897d850f`), with its report and examples |
| [04-event-features.md](04-event-features.md) | Symmetric event characterization and selection diagnostics; threshold robustness as a later follow-up | initial scope agreed; the initial report is implemented (features, evidence, selection, populations, runner, report, examples); the smoke ran (`68f51dabdb3c`) and the pilot ran on 5 epochs (run `86ed2e7fa90a`: 4 `ok`, and peanut, which failed there on a bug at its last window, re-checked `ok` under `f8a6984ae781`); the full run ran on all 242 epochs (run `30cf1cc432e9`, all `ok`), and `scripts/detector_comparison/add_state_shares.py` added each event's decoder-state shares to it |
| [05-validation.md](05-validation.md) | Simulation and held-out-tetrode validation: what a performance claim would need | parked |
| [memoryless_simulation_controls.md](memoryless_simulation_controls.md) | Simulated timing, false positives, multi-part events and a first held-out test, extending 02's comparison figure | implemented 2026-09-25 |
| `detector_comparison.md` | One row per detection method considered: input, signal, normalization, threshold rule, durations, state handling, requirements, status | removed 2026-12-06; in the git history before `1d16805e4` |

01 and 02 are independent and can proceed in parallel. 03 depends on both; the initial
diagnostics in 04 follow 03. Record the primary settings and analyses before running the
comparison. Threshold robustness follows the default-setting report, starting with a
small cost pilot; it does not block that report.

## Purpose

The field detects replay in ways that are not interchangeable, and the choice of
detector is upstream of every claim made about the events it returns. We run several
published detection methods on the same recordings and ask which events each finds,
where they agree, and what a reader should attribute a difference to.

The immediate motivation is our own non-local event cohort and its SWR-overlap split.
Agreement across methods is evidence of robustness to detection choices. It is not
independent validation of the recordings or of the encoding model, and disagreement
can reflect a different scientific target as much as different sensitivity.

The comparison characterizes the strengths and limitations of every method, **ours
included**, for the question being asked. Record a short set of expected tradeoffs (04),
use the same primary diagnostics for all inventories, and report disagreements in both
directions. Additional questions prompted by the results are allowed and identified as
exploratory. There is no ground truth in this design; accuracy, sensitivity, precision,
and calibration claims require validation such as the studies parked in 05.

The initial report contains overlap and time coverage, event differences, boundary and
segmentation summaries, selection diagnostics, and reproducibly sampled examples at the
retained default settings. It can be completed before threshold robustness. Leave-one-
tetrode-out studies, encoding refits, native-speed controls, and task-model refits are
follow-ups motivated by particular findings, not requirements for the initial report.
No method is designated the reference detector against which others are judged.

## The governing rule

**Each method runs as itself. Shared substrate is harmonized; method internals are not.**

| | harmonized | left to each method |
|---|---|---|
| **Substrate** — same recordings, epochs and speed-eligible population | ✅ | |
| **Encoding model** — each decoding-based method's own published one in the main comparison; one shared model in the control (X5) | | ✅ |
| **Method internals** — thresholds, noise models, summary statistics, event assembly, scoring rules | | ✅ |

The speed/immobility rule is shared eligibility: every method's candidates are qualified
under our canonical whole-event rule (< 4 cm/s), retaining the per-bin gates needed for
candidate assembly. Running each method under its native speed gate is a **deferred
control** (03) if needed to explain a particular difference.

Shared epochs alone do not guarantee shared observation time. Every inventory carries
the availability intervals defined in 03; comparison denominators use shared valid,
speed-eligible exposure. Missing coverage produces unknown labels, not non-detections.

Everything downstream of that is method-internal and must not be blended. Concretely,
and these are live hazards rather than hypotheticals:

- Yu's noise-threshold estimator does **not** adopt Widloski's five-bin robustified mode,
  even though both implement a mode-mirroring noise model. Yu's mode is Yu's mode; the
  robustified variant is a sensitivity check inside 01, not the default.
- No single SWR definition is imposed on the sequence cohorts. Each cohort is labeled
  under **each** SWR definition (Kay, Karlsson, Yu, Zugaro and Carey) and the matrix is reported (03). This also makes the
  label-sensitivity analysis fall out of the design rather than needing a separate sweep.
- Deviations that are *forced* — clusterless rather than sorted units, a 1-D branched
  track rather than a 2-D arena, a 500 Hz grid — are unavoidable and documented per
  method. Deviations that merely *import another method's choice* are not permitted.

## The three levels, and which one this is

Detection pipelines in the literature vary on three axes:

1. **Trigger** — what becomes a candidate event.
2. **Scoring** — what counts as replay given a candidate.
3. **Label** — what counts as "has a ripple."

**This design covers level 1**, with level 3 riding along because each cohort is
labeled under every SWR definition. Level 2 is deferred to 04.

The structural fact that organizes level 1: **a triggered method cannot detect replay
outside its own trigger, by construction.** SWR-triggered methods cannot find replay
without a ripple; MUA-triggered methods cannot find replay without a population burst.
Those are two different exclusions. An MUA-triggered inventory *can* find ripple-less
replay — a burst with no ripple — so the ripple-less question is askable from
inventories 4, 5, and 6. The question only posterior-triggered methods can ask is replay
with **neither** a ripple **nor** a burst, the cell Widloski & Foster report as
"neither." Keep the two questions separate wherever a non-SWR fraction is reported: the
inventory comparison (03) yields both cells, and they must not be conflated under the
label "ripple-less." Nor is either the paper's own classification: in this design a
ripple-less event is one with no detected SWR overlap under a stated SWR definition,
whereas Widloski & Foster also compared each event's ripple power against
duration-matched background snippets, which this design does not reproduce. Report "no
detected SWR under these definitions", with the definition attached, never "ripple-less"
as the paper uses it. That neither-cell is why the posterior-triggered family exists and
why our own pipeline is in it. Worth noting that our lab lineage moved families without
measuring the cost: Denovellis et al. 2021 and Gillespie et al. 2021 are state-space but
SWR-*triggered*, where our current pipeline is posterior-triggered.

## The nine inventories (eight detectors)

Each produces an event table over the same epochs and the same speed-eligible population.
The comparison runner reads the memoryless one under two cohorts, `published` and
`replay_criteria`, so it compares nine inventories (03): `kay`, `karlsson`, `yu`, `zugaro`, `carey`,
`mua`, `state_space`, `memoryless` and `memoryless_criteria`.

| # | Trigger | Family | Method | Status |
|---|---|---|---|---|
| 1 | SWR, consensus trace | LFP | `Kay_ripple_detector` | computed directly at the pinned package commit by `scripts/detection/run_swr_detection.py` (R3, then R10, run `056eee0dcb5a`); it is the paper's SWR source (D7, closed 2026-10-17). The canonical Spyglass `SWR_event` is its version check, not an inventory |
| 2 | SWR, per-channel with merging | LFP | `Karlsson_ripple_detector` (Karlsson & Frank 2009) | in package; computed directly by `scripts/detection/run_swr_detection.py` (R3, then R10, run `056eee0dcb5a`) |
| 3 | SWR, noise-percentile threshold | LFP | `Yu_ripple_detector` (Yu et al. 2017) | in package; computed directly by `scripts/detection/run_swr_detection.py` (R3, then R10, run `056eee0dcb5a`) — [01](01-yu-swr-detector.md) |
| 4 | MUA high-synchrony events | population rate | `multiunit_HSE_detector` | exists (`MUA_event`) |
| 5 | Posterior threshold | decoding | our state-space non-local detection | exists (`non_local_event`) |
| 6 | Posterior sequence | decoding | Widloski & Foster 2025 | implemented (`memoryless_sequence/`, `scripts/detection/run_memoryless_detection.py`); ran on all 242 analyzed epochs (`e2331f976fd1-seed20260922`; control `e2331f976fd1-seed20260922-decoderencoding`); the pilot checks (null validation, two sensitivities) were dropped by the lead on 2026-10-28 — [02](02-memoryless-sequence.md) |
| 7 | SWR, one channel, two thresholds | LFP | `Zugaro_ripple_detector` (the `FindRipples` lineage: Hirase and Zugaro, FMAToolbox; Csicsvari et al. 1999 as ancestor) | in package; computed directly by `scripts/detection/run_swr_detection.py` on one CA1 channel per epoch (R3, then R10, run `056eee0dcb5a`) — see below |
| 8 | Ripple power and multiunit activity jointly | joint LFP × rate | `Carey_candidate_detector`: the Hilbert configuration of the Carey et al. (2019) code (vandermeerlab `GenCandidateEvents`), with its theta and single-channel rules; not the published detection (differences below) | in package (PR #17; `normalization_mask` since `9766fd4`, pinned from `e1decf2`); decided 2026-10-17; runner `scripts/detection/run_carey_detection.py` built and tested, and run on all 242 epochs (run `fa6537e48bcf`, before the theta gate and the one channel of 2026-11-30) — see below |

1, 2, 3 and 7 are four different SWR *algorithms*, not four thresholds on one algorithm:
Kay thresholds a root-sum-of-squares consensus trace, Karlsson detects per channel and
merges, Yu uses a median consensus with a noise-percentile threshold, and Zugaro bounds
one channel's smoothed squared ripple band at 2 SD and keeps the events that peak above
5 SD. Their aggregation and event-assembly rules can produce different populations and
boundaries; the comparison measures those differences rather than assuming an ordering
of sensitivity.

The `ripple_detection` package supplying 1, 2, 3, 4, 7 and 8 is
[Eden-Kramer-Lab/ripple_detection](https://github.com/Eden-Kramer-Lab/ripple_detection);
Spyglass reaches 1 and 2 through `RippleTimesV1`. For the comparison, 1, 2, 3 and 7 are
computed directly by calling the package at its pinned commit, one epoch at a time, in
`scripts/detection/run_swr_detection.py` (the refresh design's Stage 3,
[2026-10-03-full-pipeline-refresh-design.md](../2026-10-03-full-pipeline-refresh-design.md)).
Kay, Karlsson and Yu read the same stored CA1 ripple band; Zugaro reads one referenced
raw channel from the same CA1 electrodes and references. All four share the epoch's
speed trace and time span. The runner checks that the raw LFP, re-filtered as Spyglass
filtered it, reproduces the stored band. It also checks Kay against the canonical
`SWR_event` twice: Kay at the pinned commit on Spyglass's own inputs (the package version
alone), and the direct Kay inventory (version and inputs together). Populating them
through Spyglass is deferred to the end and must reproduce the direct inventories.

**Decision D1, resolved (2026-10-17).** D1 in the comparison plan
(`.claude/docs/plans/replay_detection_comparison/PLAN.md`, removed 2026-12-06; in the git history before `757ab3273`) asked whether Zugaro, Long and
Carey get project inventories or stay as package-only comparison rows. Zugaro gets one
(inventory 7, refresh design R3, 2026-10-03). Carey gets one (inventory 8, below). Long is
dropped: it needs a stratum radiatum channel, and every tetrode in this dataset targets CA1
stratum pyramidale ([task description](../../task_description.md), "Neural implant").

**Inventory 7, Zugaro.** Zugaro runs with the
Buzsáki-lab Databank files' settings: a 120–180 Hz Butterworth band-pass of order 3,
zero-phase; events bounded at 2 SD and kept if they peak above 5 SD; events closer than
50 ms merged with no length cap; no minimum duration; events longer than 150 ms then
dropped. It reads one channel per epoch, chosen by buzcode's `bz_GetBestRippleChan` rule
from the CA1 candidates. The refresh design lists the filter design and the departures
from the lineage (Stage 3, "Where this run departs from the lineage"). One more departure:
channel selection's moving RMS (13 samples at 1000 Hz) truncates its window at gaps and
stretch edges (NaN-aware), where the package's own Zugaro moving average zero-pads
(`np.convolve(..., mode="same")`); it affects the 6 samples at each end of a stretch.

**Inventory 8, Carey.** This inventory is the Hilbert configuration of the Carey et al.
(2019) code, with its theta and single-channel rules. It is not the published detection;
the differences are listed below. It is a fifth SWR definition: a column of the SWR label
matrix (X6) and one of the triggered inventories in the neither-ripple-nor-burst cell.

*What the published candidates were* (checked 2026-11-30 against the candidate files
released with the paper, vandermeerlab/papers `Carey_etal_submitted/SWRcandidates/`, the
vandermeerlab code at `82ba3fe` and `ad0bbd4`, and the preprint's Methods, bioRxiv
10.1101/397950 v2, "SWR event detection"). The released files record their own making:
`precand` with threshold 4 and a 20 ms minimum. Its ripple score is the spectral score
`amSWR`: a 60 ms sliding spectrum compared with a template spectrum made from ripples
picked by hand for each session, frequencies below 100 Hz left out. This score has no
ripple band. It is combined with the multiunit score `amMUA` by a geometric mean, the
joint score is rescaled to a mean of 0.5, and one level, 4, sets both detection and
bounds (`precand.m` at `ad0bbd4`: lines 13-14, the default threshold 8, set to 4 by the
call; 34-36, the geometric mean and the rescaling; 40-47, the crossings of that same
level). Then the candidates are restricted by speed, by theta (z < 2 over the whole
recording), by the 20 ms minimum and by at least 5 active cells. The paper's analyses
load these files (`LoadCandidates` with an empty suffix). `PAPER_Generate_Candidates.m`
(January 2016: the Hilbert score, `MUAmethod 'none'`, threshold 3) writes
`-candidatesPAPER` files that none of the paper's analyses load; it is not the published
method.

*What we run* (the lead's decisions of 2026-11-30: "lets do Carey correctly", "the theta
gate and the one channel", "zugaro choice is fine", "original band", "Carey A";
the removed plan's D10, in the git history before `757ab3273`). `Carey_candidate_detector` at the package default, which is the lab code's
Hilbert configuration (`GenCandidateEvents.m` with `OldWizard.m` and `amMUA.m`): the
ripple score and the multiunit score combined by a geometric mean, the joint score
z-scored, events bounded where it exceeds 1 and kept if it peaks above 3
(`GenCandidateEvents.m:58-59, 164-168`). From the published method it takes two rules:

- **The theta gate.** The 6–10 Hz envelope of one raw theta channel (Butterworth with
  four poles, forward and backward, then the Hilbert envelope, not smoothed), z-scored; a
  candidate is kept only if its whole span lies inside a period where z < 2 (periods
  merged across gaps under 50 ms, kept if longer than 50 ms). This is the code's rule
  (`GenCandidateEvents.m:199-224`, with `FilterLFP`, `LFPpower`, `TSDtoIV` and
  `restrict`), at the package defaults. The channel is the raw LFP of the first electrode
  of the epoch's `theta_5_11` band, the corpus callosum tetrode `get_theta` reads
  (`get_theta_raw_lfp`), at the stored band's samples. All 242 analyzed epochs have one,
  the same tetrode on every day of an animal; an epoch without one is refused, not run
  without the gate.
- **One ripple channel.** The channel the project's Zugaro rule chooses: buzcode's
  `bz_GetBestRippleChan` (`best_ripple_channel`) over the referenced raw LFP of the CA1
  electrodes rule R-T kept (inventory 7). The Carey run computes it with the same function
  from the same inputs (`choose_carey_channel`) and fails the epoch unless it equals the
  channel the SWR run recorded for Zugaro, so neither can go stale without the other.

The ripple band is that of the code's Hilbert option, not of the published spectral
score, which has none: we use it because we run that option, by the lead's decision. The
channel's raw LFP is band-passed at 140–250 Hz with a Butterworth of four poles
(`fdesign.bandpass('N,F3dB1,F3dB2', 4, 140, 250)`, -3 dB single-pass at each edge),
forward and backward (`OldWizard.m:43, 58-62`; `FilterLFP.m:23, 86-88, 127`;
`carey_ripple_signal`). The stored 150–250 Hz band is read only to check that the inputs
are the SWR run's. After the filter the steps are the package's, as in that option: the
Hilbert envelope (`OldWizard.m:68`), smoothed with a Gaussian of 10 ms SD over +/-30 ms
(`gausskernel(60, 20)` at 2 kHz, `ConvTSD` `'wizard'`, `OldWizard.m:80-81`), rescaled to
mean 1. The package filters and smooths within each gap-free stretch (the filter's
settling samples at each end unobserved); the code filters and convolves the whole
record at once. The roll-off of four poles is gentle: the zero-phase gain is 0.62 at
145 Hz, 0.5 at 140 and 250 Hz, 0.34 at 260 Hz and under 0.08 at 300 Hz, where the stored
FIR band passes 0.5 at 145 Hz and almost nothing at 260 Hz.

*The differences from the published method that remain*, each with whether it can be
followed:

1. The ripple score is Hilbert band power, not the spectral score from ripples picked by
   hand. It cannot be followed: there are no hand-picked ripples, and the lead chose not to
   approximate them with a template of our own.
2. The threshold rule is z 1 for bounds and 3 for the peak, not one cut at 4 on the
   mean-0.5 scale. The value 4 has its meaning only with the spectral score.
3. The scores and the theta z-score are normalized over the run epoch (its position span,
   less the artifact mask and the time outside the decode span), not over the whole
   recording with rest. The lead's decision (no sleep or rest epochs). Its measured
   consequence, on 11 trial epochs (2 or 3 of each animal, 2026-11-30): 0.2 to 1.1 % of
   immobile time per animal is at or above the theta threshold. On the final ripple
   signal (the channel's raw LFP at 140–250 Hz) the gate removes 6 of 1815 candidates
   (0.3 %); on the channel's stored 150–250 Hz band it removes 7 of 1811 (0.4 %), all
   overlapping a Kay event. In both, every removed candidate is immobile and the gate
   changes the bounds of none (trial run from commit `cb22aad6`;
   `.claude/research/2026-11-30-carey-theta-gate/`). Theta during running
   dominates a run epoch, so z = 2 is a high bar inside it.
4. Each tetrode's multiunit train stands in for one sorted unit, for
   `minimum_active_units` and for the per-unit `spike_cap`. There are no sorted units in
   HPC; this is a coarser count than sorted cells.
5. The ripple channel is chosen by the Zugaro rule, not by hand (`ExpKeys.goodSWR`,
   "filenames with good SWR quality", `GenCandidateEvents.m:92-93`). The lead's decision:
   the hand choice cannot be reproduced. The multiunit score does not depend on the
   channel (`amMUA` takes only its time vector).
6. The LFP is sampled at 1 kHz, not 2 kHz.
7. The theta channel is the project's corpus callosum tetrode. What kind of channel the
   original's `ExpKeys.goodTheta` was is not established.

Two places where the paper's text and its code differ, not established for our purpose:
the speed limit (4 cm/s in the text, 10 pixels/s in the code; we use the shared 4 cm/s
rule) and the decoding window.

Each Carey run records this rule (`swr_detectors.carey_rule`: the settings, the
`ripple_detection` version, the channel rule, the ripple filter and the theta source).
The inventory comparison refuses a Carey run made by another rule, or against another
SWR run or artifact run than the ones it reads (`swr_detectors.carey_run_problem`), and
records the rule in its own settings. The event features refuse a comparison whose
recorded Carey rule is not the current one, and record it in turn; the events summary
marks every Carey value pending while the event features run it reads records another
rule or none. Figure 2 reads the event features run pinned in
`pinned_runs.EVENT_FEATURES_RUN` and does not check the rule itself.

The Carey run also refuses a broken theta channel: one finite on less than half of the
samples (`MINIMUM_THETA_FINITE_SHARE`; the real raw LFP has no NaN sample) and a constant
one, which would pass every event. The joint score and the theta z-score are both taken
over the samples the detector treats as valid; the ripple filter's settling samples
(40 at each end of each gap-free stretch) are not among them.

The time grid is the LFP's, with each tetrode's spikes binned onto it. Carey's artifact
handling is the one the other four SWR detectors have: the package's `normalization_mask`
(`ripple_detection` `9766fd4`) leaves the masked samples out of its normalization, and an
event that touches the mask is dropped.

## Scope boundary: clusterless compatibility

HPC in this project is decoded clusterless. That excludes every method requiring
spike-sorted units, and the exclusion is principled rather than convenient — it should
be stated in the paper, because otherwise the absences read as oversights.

| method | needs sorted units? | in scope |
|---|---|---|
| SWR triggers — Kay, Karlsson, Yu 2017, Zugaro | no (LFP) | ✅ |
| Joint ripple × multiunit trigger — the Hilbert configuration of the Carey et al. (2019) code | no (LFP and multiunit; tetrodes stand in for units) | ✅ |
| MUA trigger — `multiunit_HSE_detector` | no (spike times) | ✅ |
| Posterior triggers — ours, Widloski port | no (clusterless encoding model) | ✅ |
| HMM over units — Maboudi et al. 2018, eLife 34467 | **yes** | ❌ for HPC |
| Immobility- vs movement-associated place cells — Yu et al. 2017 | **yes** | ❌ for HPC |
| Theta-cycle coactivity — Yu & Frank 2021 | **yes**, and wrong epochs | ❌ |

Two of these deserve their reasons recorded rather than a bare exclusion:

- **Maboudi et al. 2018** ("Uncovering temporal structure in hippocampal output
  patterns") fits an HMM with 30–50 latent states to population burst events themselves,
  with no place fields and no behavioral training data, then scores replay as model
  congruence against a transition-matrix shuffle. It is a genuinely different family —
  unsupervised sequence structure with no spatial template — and reports 60.9% event-level
  agreement with Bayesian replay detection. **Deferred, not rejected**: it could run on
  mPFC/OFC sorted units as a separate comparison.
- **Yu & Frank 2021** detects nonlocal representations from theta-cycle coactivity
  *during movement* (> 2 cm/s) and explicitly excludes SWR periods. Despite the shared
  phrase "nonlocal hippocampal representations," it and our detector examine disjoint
  time periods for different phenomena. Including it would be a category error.

## Cross-cutting decisions

Method-specific decisions live in the component specs. These apply across the comparison.

| # | Decision | Reasoning |
|---|---|---|
| **X1** | Compare detection *triggers* (level 1); defer scoring (level 2) to 04 | The trigger is upstream of everything else and determines which of the ripple-less and neither-ripple-nor-burst questions each inventory can ask at all. What level 1 actually compares, though, is the event inventories of complete pipelines: acceptance criteria, significance filters and boundary rules differ between them too, so a disagreement between two inventories is not attributable to the trigger alone |
| **X2** | Nine inventories (eight detectors), not two | A within-family comparison of two posterior-triggered methods cannot say what the standard SWR/MUA pipelines would have found |
| **X3** | Harmonize substrate, not method internals | Comparability without blending; see the governing rule above |
| **X4** | Shared whole-event < 4 cm/s eligibility for every method; native-speed controls are deferred | Apply the same eligibility criterion to each method's candidates. Different event boundaries can still affect qualification |
| **X5** | Run each decoding-based method on its own published encoding model in the main comparison; the run in which both read one encoding model is the control | The memoryless detector fits its own running-only encoding model, as Widloski & Foster did (> 10 cm/s, 8 cm kernel; `--encoding paper`, the default, `memoryless_sequence/encoding.py`); the state-space detector reads the decoder's. The shared-input control (`--encoding decoder`) runs the memoryless detector on the decoder's model, so a difference that survives it is one of temporal inference and event selection, not of encoding |
| **X6** | Label every cohort under every SWR definition; report the matrix | Imposing one definition would blend methods, and the matrix delivers label sensitivity for free |
| **X7** | Clusterless compatibility bounds the factorial | See the scope boundary above; stated so the exclusions are legible |
| **X8** | Each cohort gets its own key; cohorts relate only by temporal overlap, never by shared ids | `event_id` hashes are cohort-dependent, so a shared key would mis-join silently (CLAUDE.md on atomic regeneration) |
| **X9** | Record the primary configuration and analyses; report all primary contrasts symmetrically and label subsequent exploratory analyses | Objectivity depends on fair measurements and reporting, not on a frozen list of expected weaknesses. Keep original results and any changes traceable |
| **X10** | Retain threshold robustness as a planned follow-up after the default-setting report, beginning with a small cost pilot | Reuse valid cached work, measure the expensive re-decoding/shuffle costs, and choose a limited scope before expanding. Until run, robustness to thresholds is unassessed |
| **X11** | Record observation availability for every detector and use shared exposure for comparisons (03) | Missing recordings, window support, or outputs must not create apparent detector-only events or ripple-less labels |

## Reference material

Vendored source for the Widloski method is at
[reference/widloski_foster_2025/](../../../reference/widloski_foster_2025/), whose README
records provenance, licenses, the pinned commit, and the functions absent from every
published source. The Frank-lab source of the Yu et al. (2017) detector is at
[reference/yu_2017_franklab/](../../../reference/yu_2017_franklab/).

The lab's <!--v:survey.papers-->57<!--/v-->-paper survey of detection and decoding
settings is Supplementary Table S1,
[paper/tables/table_s1_literature_parameters.csv](../../../paper/tables/table_s1_literature_parameters.csv),
the paper's one copy, audited against each paper's methods, supplement and released code.
[literature_parameter_corrections.md](literature_parameter_corrections.md) records the
first round of corrections to it (2026-09-21).
