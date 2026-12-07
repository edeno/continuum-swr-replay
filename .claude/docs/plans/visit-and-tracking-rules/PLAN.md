# Well-visit and tracking rules (parked; a future task)

**Status (2026-12-04 11:21 PST):** parked by the lead: "lets make this a future thing to do on a branch and
focus on the mPFC analysis and getting it merged along with the other session". Nothing here is applied. No
code, table or fit has changed. The rate, content and mPFC series merge with the present visit definition.

**When it is taken up:** at the planned rebuild of the tables (`regression-convention/phase-13-rebuild.md`, on
`content-series`). Every rule below changes which seconds and events are in a visit, so it changes the event,
stop and time-bin tables and every fit after them. The reader of the visits and the tables are shared code
owned by the session `continuum-swr-regression`; that session is told before any of it is touched.

**Every number in this file is a diagnostic** of the tables as the studies read them (242 epochs; 44,592 visits; 301,373
analyzed seconds), not a reported value. The 238 epochs analyzed now hold fewer visits (43,791 in the
regression session's reproduction of 2026-12-06, branch `visit-rules-stage1`; not recounted here). The studies are on this branch under `.claude/research/` (scripts
and tables; the workers' reports were returned as text and are summarized here).

## What the lead has decided

| When (PST) | Decision | The lead's words |
| --- | --- | --- |
| 2026-12-03 | The long-visit rule must be the same in every analysis and needs a scientific reason | "We probably need to be consistent across all the analysis of excluding these long visits at the end but we need a good reason and threshold to justify the exclusion scientifically." |
| 2026-12-04 | Still wants to exclude the long visits (no cap value chosen) | "I'm still interested in excluding the long visits." |
| 2026-12-04 | Position is tracked again with DeepLabCut before the next decode | "I would like to retrack before the next time we redecode. It does affect the encoding model of the decoder (although we could exclude those times there). For chimi, if the experimenter is handling the rat, we should just exclude those times" |
| 2026-12-04 | Of the tracking mask, the camera-gap test and the long filled-in-gap test are accepted in principle | "1, 2 are easy to justify" |
| 2026-12-04 | All of it is a future task on a branch | (quoted above) |
| 2026-12-04 13:13 | No 60 s limit on the mPFC held-out score either, until the rule is chosen. Figure 6's held-out panels keep the day with the 17-minute visit (j16 2021-07-06), which sets their wide intervals | "for the 60 s, we will wait until we choose the masking rule" |

## What is still open for the lead

1. The cap on time since arrival: 60 s (recommended), 20 s, or none.
2. The tracking mask: parts 1 and 2 below, or part 1 alone.
3. Whether analyzed time runs from the first poke-in to the last poke-out of an epoch.
4. Whether the turned-around correction and the time-away mask are applied (recommended: both).
5. Which epochs are tracked again, and who runs it (it writes to the lab's database: the lead's step).

## The proposed rules, in the order the visit reader would apply them

### 1. Beam breaks by a turned-around rat are not pokes (`2026-12-04-turned-around-pokes/`)

A poke bout is ignored when the head is more than 12 cm from the port point, the head points more than 90°
away from the port, the position is not filled in, and the visit already has an earlier real bout.

- Real pokes have the head within 2.2 to 3.8 cm of the port point (99th percentile, by epoch).
- Blind video check, two rounds (`tables/video_judgments_blind.csv`, `video_judgments_blind_2.csv`). The rule
  was changed after round 1 (its first version called 14 nose pokes turned-around), so only round 2 is a clean
  test of the final rule: of its 25 bouts the rule calls turned-around, 21 are, 0 are nose pokes, 4 unclear
  (the split by the rule's call is the regression session's item-by-item count of 2026-12-06; round 2 holds 45
  judged bouts: 21 turned, 19 nose pokes, 5 unclear). Over both rounds: of 51 bouts called turned-around, 43
  are, 0 nose pokes, 8 unclear; of 55 called real, 49 are nose pokes, 0 turned-around. Do not quote the
  two-round count as the test of the final rule.
- Effect: 221 bouts, 282 s of beam time (0.20 %), in 106 visits. 96 visits end earlier, 881 s leave in-visit
  time (0.55 %), 311 events (66 SWR, 245 No SWR). No visit start changes.
- It does not shorten the long sits. Table: `tables/flagged_bouts.csv`.

### 2. Time away from the well is not in-visit time (`2026-12-04-visit-excursions/`)

When the animal goes more than 50 cm from the port for 1 s or more with the beam off and then returns and
pokes again, the visit stays one visit and the time away is masked.

- The largest distance during a visit has a natural gap at 45 to 55 cm (a leaf arm is 52 to 57 cm long).
- 18 excursions in 17 visits; 18 of 18 are real on video. Time away 380 s (0.24 %), 55 events.
- A second poke after returning is never rewarded (20,804 of 20,805 pump onsets are at the first poke), so
  splitting the visit would create unrewarded visits that are not omissions.
- Treatments compared (`tables/treatments_summary.csv`): no change; split (18 new unrewarded visits, the
  arrival clock restarts, the trial counter shifts for 2,660 events); truncate at leaving (1,650 s, 775
  events); **mask the time away (380 s, 55 events; recommended)**; drop the visits (1,798 s, 844 events).

### 3. A cap on time since arrival (`2026-12-03-long-visits/`)

Rows and events later than the cap after the first poke-in are not analyzed.

- 122 of 44,592 visits last more than 20 s: 16 immobile at the well, 77 at the well and moving, 29 leave and
  return, none an artifact. All 6 visits over 300 s were watched: sits of 6 to 21 min (5 chimi, 1 j16).
- Of 11 watched visits of 20 to 60 s, 7 stay at the port poking repeatedly (median 6 unrewarded or 12
  rewarded poke bouts, against 1 or 4 in visits under 20 s). These are task behavior, the reason for 60 s
  over 20 s.
- Removed: at 20 s, 4.7 % of immobile time, 7.0 % of SWR events, 9.4 % of No SWR events; at 60 s, 3.6 %,
  6.0 %, 7.3 %.
- Why a cap at all: the mPFC held-out scores fail in the fold that holds a 1,032-s visit (a unit's firing
  changes inside the sit; see `mpfc-cv-outliers`), and the rate folds show the same mechanism mildly. The
  regression session's refits (not verified here) say a 60 s cap moves the rate fits almost as much as 20 s.
- Sensitivity checks to report with it: 20 s and no cap.

### 4. Times of poor position tracking are masked (`2026-12-04-tracking-quality/`)

A "lost stretch" is a run of frames where the tracker lost the LEDs (frames the upstream rule replaced by a
straight line in LED epochs; likelihood under 0.95 or missing in DeepLabCut epochs). Mask the whole stretch
when either holds:

1. a visit's first poke-in falls inside it, with the head more than 10 cm from that well at the poke (the
   test the study's code applies, `rule_v2.py`, and the rule the videos judged: 30 stretches; without the
   distance test 32); or
2. it lasts 2 s or more and the positions at its two ends are 10 cm or more apart.

Camera gaps (timestamps missing for 0.5 s or more) are masked as well.

| Option | Stretches | Masked | No SWR events in visits, found / expected | Video: wrong / right |
| --- | --- | --- | --- | --- |
| Parts 1 or 2 | 30 | 167 s | 42 / 18.4 | 25 / 1 |
| Part 1 alone | 25 | 144 s | 39 / 14.1 | 24 / 0 |
| Every lost stretch of 0.5 s or more | 358 | 529 s | 75 / 44.1 | 25 / 11 |
| Every lost stretch of 2 s or more | 53 | 252 s | 53 / 26.8 | 20 / 2 |
| Every lost stretch of 5 s or more | 20 | 160 s | 38 / 18.3 | 13 / 1 |

- A lost stretch that spans a first poke is wrong in 25 of 27 cases (`tables/opt_calibration.csv`), at every length, so no distance test is
  needed there.
- Stretches the rule leaves alone: 59 No SWR events against 49 expected (p = 0.09).
- The decoder agrees without using pokes (immobile time in visits): inside the mask it is in the Local state
  38 % of the time and decodes a median 20 cm from the tracked position; in ordinary time 73 % and 5 cm.
- Dropped tests: "frozen but accepted" position (2 cases; a stuck tracker cannot be told from a still
  animal) and impossible speed (17 s, no events).
- Missed by every option: reflection locks at the start of chimi's epochs (2020-02-21 `02_r1`, `06_r3`,
  `08_r4`; 02-22 `04_r2`, `08_r4`; 02-18 `06_r3`). Rule 5 removes most of that time; tracking again removes
  the cause.
- Tables: `tables/opt_options.csv`, `opt_calibration.csv`, `opt_not_in_B.csv`, `opt_decoder_check.csv`,
  `v2_video_cases.csv`.

### 5. Analyzed time from the first poke-in to the last poke-out

The interval `"<epoch> noPrePostTrialTimes"` starts 5 s before the first poke in nearly every epoch (up to
75 s in chimi) but ends at the recording's end in 239 of 242 epochs: 1,976 s after the last poke-out in all
(0.6 %), median 3.6 s, 54 epochs over 10 s, the longest 120 s. The models and Figures 2 to 5 read in-visit
time only, so they do not use it; the encoding model, the decoder validation and the detectors do. Proposed:
clip analyzed time to first poke-in through last poke-out in our loader.

## Tracking again with DeepLabCut (the lead's step; it writes to the database)

- 17 analyzed epochs already have DeepLabCut position (model `fix_tracking_ELD`, project
  `/stelmo/nwb/deeplabcut/projects/fix_tracking_ELD-Eric_Denovellis-2025-08-14`; green and red LED; trained
  on 20 videos: 9 j16, 6 senor, 3 wilbur, 2 chimi, none of peanut; `DLCCentroidParams` and
  `DLCOrientationParams` `green_red_LED`, `DLCSmoothInterp` `default`). The loader takes it when an epoch has
  exactly one `DLCPosV1` merge entry.
- Candidates: chimi's reflection-lock epochs above, and the epochs with the most lost time (j16 2021-07-08
  `14_r7`, chimi 2020-02-20 `02_r1`, j16 2021-07-12 `06_r3`, j16 2021-07-06 `10_r5`, peanut 2020-12-01
  `02_r1`). Whether the model handles reflections, and peanut, is untested.
- Counting rows of a restricted `PositionOutput().merge_restrict()` view with `len()` returns 0 even when
  rows exist; use `.fetch("merge_id")`.

## Work, when the lead says go

1. The lead settles the five open points.
2. Tell `continuum-swr-regression`; agree who changes the visit reader and the loader.
3. One function for the visit rules in the visit reader, with the rules in the order above; a failing test
   per rule first, on small hand-made visits; each dropped second and event keeps a reason, as the artifact
   rule does.
4. Check on real data before the rebuild: the counts above are reproduced by the new reader.
5. The rebuild regenerates the tables as one set, then the fits.

## Not checked yet

- The 2 stretches (10 s) that part 2 flags in DeepLabCut epochs, on video.
- A refit of the mPFC fold without rows after 60 s (only the score was capped).
- `peanut20201202_14_r7` visit 56 has no video sheet (its position series has 6 columns).
