# A visit whose tracked head is never at the port it pokes (2026-12-18)

Status: implemented and **active**: the lead approved the rule and its 12 cm on
2026-12-18 ("Decided" below). Asked for by the lead on 2026-12-18, to be applied at the
next rebuild of the tables; the branch waits for that rebuild ("Before the rebuild").

The code is `visit_rules.head_never_at_port_intervals` (the constant
`visit_rules.HEAD_AT_PORT_MAX_CM`), assembled in
`detection.artifacts.analysis_only_run.visit_rule_intervals` and stored by the run of
analysis-only intervals with the reason `head_never_at_port`, which is one of
`analysis_exclusions.DEFAULT_ACTIVE_REASONS`.

**Where the numbers come from.** Every number below is a dated measurement of
2026-12-18 on the 238 analyzed epochs (43,836 visits, 190,102 poke bouts, 60,903
analyzed events of `content_maps/events.parquet`), from the session cache's poke bouts
(rule 1's statistics), the decode frames' head position and the raw NWB files' LED
frames. The scratch study that made them is not in the repository; this note is its
record. No summary in `paper/reported/` holds these numbers.

## The physical fact

A beam break at a port means something is in the port. During a nose poke the nose is
in the port, so the head is at the port point (rule 1's real-poke distance, 12 cm,
`TURNED_AROUND_DISTANCE_CM`). A turned-around animal can break the beam with its body,
with its head up to 45 cm away (the largest distance of a bout rule 1 ignores), but
every visit starts with a nose poke: rule 1 never ignores a visit's first bout. So in a
visit whose tracked head is never at the port, the tracked position and the beam
contradict each other: the tracked position is wrong, or the beam was broken by
something other than the animal (the video check below found both: 21 visits and 1).

## The rule

A visit none of whose poke bouts of known geometry has its median head within
`HEAD_AT_PORT_MAX_CM` (12 cm, the same value as rule 1's) of the port point is labeled
whole, from its first poke-in to its departure. The statistic is rule 1's own
`distance_from_port_cm`, stored in the session cache for every bout. A bout of unknown
geometry (before the first position sample) says nothing; a visit with no bout of known
geometry is not labeled (it has no analyzed time). Each interval carries the visit, its
first poke-in and the closest bout's distance. The rule adds no new value: the 12 cm is
rule 1's.

## The evidence

**The distance it cuts.** Of the 43,793 visits with a bout of known geometry, 43,769
have a bout within 6 cm of the port point; none has its closest bout between 6 and 8 cm.
The others' closest bouts are 8.5 cm (one visit, a real poke: both LEDs seen, the head
drifting from 4.7 to 9.5 cm from the port point while the animal pokes), 10.3 cm (one
visit, a wrong spot whose filled-in line passes the port once) and 15.6 cm or more
(22 visits). Any value from 11 to 15 cm labels the same 22 visits. Per bout there is no
such gap: the bouts rule 1 keeps, not filled in, thin out from 6 to 25 cm (188 at 6-8
cm, 81 at 8-10, 28 at 10-12, 22 at 12-15, 15 at 15-20, 3 at 20-25) and the bouts it
ignores lie at 12 to 45 cm, so a per-bout test would cut a continuous tail.

**What it labels.** 22 visits, 71.1 s (66.4 s inside the analyzed spans), 7 analyzed events (chimi 7 visits, j16 3,
peanut 5, senor 2, wilbur 5; the events: chimi 4, senor 3). All 22 are LED epochs. The
7 events are those of the three visits that started the study:

1. senor20201105_02_r1, visit 181 (port 5, the epoch's last): the raw LED tracker output
   is frozen. Both LEDs repeat exactly the same values for 128 frames (4.27 s, every
   frame accepted by the upstream rule), from before the poke-in to the epoch's end,
   85 cm from the port point.
2. chimi20200221_02_r1, visit 1 (port 1, 11.8 s), and
3. chimi20200222_04_r2, visit 2 (port 1, 4.6 s; its first poke-in is 1 s before the
   first position sample): a second bright spot at a fixed place, about 47 cm from the
   port toward the track's center (median raw reading 182.8, 134.0 cm and 184.1,
   135.3 cm), is read as an LED. In visit 1, of 352 raw frames, 125 have both LED
   readings at the spot (accepted, the frame 47 cm off), 195 have one reading at the
   port and the other at the spot (rejected: the LEDs 9 cm or more apart), and 1 has
   both at the port. Visit 2: 38, 88 and 5 of 136. The rejected frames are filled in
   between accepted frames at the spot, so the lost stretches are short (the longest
   0.73 and 0.83 s) and their ends sit at the same spot (median displacement 1.0 and
   0.8 cm): rule 3's long-stretch clause (2 s and 10 cm) cannot fire. The rejected
   frames keep the true head at the port in one LED reading. A video check of the three
   visits (by the coordinator, 2026-12-18) found the head at the port in all three.

The other 19 visits hold no analyzed event: 17 are visits of 0.3 to 9.2 s whose bouts
are all filled in (a lost stretch); in chimi20200221_08_r4, visit 3 (13 bouts, 5 filled
in, its first poke-in 3.7 s before the first position sample) the head is tracked 58 to
62 cm away; and in peanut20201128_02_r1, visit 180 (1.1 s, 9 s before the epoch's end)
161 cm away.

**A trial run of the analysis-only intervals** with the rule, on the 238 analyzed epochs
(2026-12-18, into a scratch folder), gave the same 22 intervals, and every other interval
of every epoch equal to the pinned run's (`6637f4dcb641`). 17 of the 22 visits overlap a
`lost_tracking_at_first_poke` interval, which covers only the lost stretch holding the
first poke-in (in chimi20200221_02_r1, visit 1: 0.03 s of the 11.8 s); the senor visit
touches only `after_last_poke_out`, and chimi20200221_08_r4 visit 3, chimi20200222_04_r2
visit 2 and peanut20201128_02_r1 visit 180 touch no other reason.

**What it does not label.** The seven visits where the animal sits 25 to 43 cm down the
arm mid-visit (their closest bouts are within 2.3 cm of the port point) and every bout
rule 1 ignores (none lies in a labeled visit). It misses one wrong-spot visit
(chimi20200221_06_r3, visit 2, no analyzed event), where the filled-in line between an
accepted frame at the port and the spot passes 10.3 cm from the port point in one bout.

**Repeated frames and a still animal.** Exactly repeated raw frames are common: 502,454
of 9,067,640 raw frames repeat the one before. Runs of 3 or more identical frames: 67,241;
runs of 30 frames (1 s) or more: 33, of which only 2 are all accepted (the senor run of
128 frames, and a still animal at the port, 30 frames, 1.0 s, speed 0.1 cm/s). The other
long runs are frames the upstream rule already rejects. A test on repeated frames would
need a length between 30 and 128 frames, fitted to one case.

## The video check

The rule's calls were checked against the run camera's video on 2026-12-18, by the
coordinating session and not by the rule's author, on a case list fixed before any frame
was read (seed 20261218): every labeled visit, the 12 kept visits nearest to firing, 12
kept visits at random, the visits known to be real behavior (sits down the arm,
turned-around bouts) and the visits a rejected candidate calls otherwise; 92 visits, of
which 89 have video (three senor epochs have no video record). For each visit, frames
before the arrival, at up to four beam breaks, at the tracked head's farthest point and
after the departure, with the port and the tracked head drawn on them. The judgments are
an assistant's reading of the frames, not a person's.

- **Labeled (22 of 22 seen).** In 21 the animal's head is at the port while the beam is
  broken and the tracked head is 16 to 99 cm away: a tracking error. In 1
  (peanut20201128_02_r1, visit 180, one bout of 1.1 s, no analyzed event) the tracked
  head is on the animal, on the far side of the track, and no animal is at the port: the
  beam was broken by something else. The label is right in both cases (no visit by the
  animal with a known position), for different reasons.
- **Kept, nearest to firing (12).** 11 have the tracked head on the animal at the port.
  1 is a tracking error the rule misses: chimi20200221_06_r3, visit 2 (5.5 s, no analyzed
  event), where the tracked head is 49 to 61 cm away for all but the first bout (5.3 s),
  and no other label covers it.
- **Kept, known real behavior (11 seen) and at random (11 seen).** The tracked head is on
  the animal in every frame; a beam break with the head 13 to 25 cm away is a
  turned-around animal, as rule 1 says.
- **Kept, a rejected candidate calls otherwise (33 seen).** None is a visit with the
  position wrong throughout. In 6 the tracked head lags 12 to 68 cm behind an animal
  already at the port for the first 0.05 to 10 s of the visit; in each the pinned run's
  `lost_tracking_at_first_poke` already covers that stretch whole, and no analyzed event
  starts in it. 5 lie before the first position sample (no tracked position, no analyzed
  time). In one of the six (chimi20200222_08_r4, visit 2) the tracked head also jumps to
  the second bright spot for a fraction of a second after it first reaches the port;
  such short jumps inside a visit that is otherwise tracked are covered by no rule and
  were not counted over the cohort.

## The alternatives, and why not

| Candidate | Visits | Seconds | Analyzed events | Known cases caught | Known false labels |
|---|---|---|---|---|---|
| **head never at the port (this rule)** | 22 | 71.1 | 7 | 3 of 3 | none found |
| a2: no bout a real poke (within 12 cm and not filled in) | 43 | 134.0 | 15 | 3 of 3 | 21 visits whose one bout is filled in at the port (mostly j16 DeepLabCut epochs), 8 events |
| b: around each kept bout beyond 12 cm, to the last and next bout within 12 cm | 56 | 594.0 | 74 | 3 of 3 | 3 of the 7 sit-down-the-arm visits, 16 turned-around bouts |
| b50: as b, bouts beyond 50 cm | 11 | 32.4 | 3 | 1 of 3 | none found |
| c: exactly repeated raw frames counted as lost for rule 3 | 2 intervals | 10.0 | 3 | 1 of 3 | none found |
| d1: the whole visit when the head at its first poke-in is more than 10 cm from the well node | 70 | 400.9 | 27 | 3 of 3 | 5 visits whose head reaches the port (median 0.5 to 13.9 cm from the port point), 20 events |
| d2: from the first poke-in until the head is within 10 cm of the well node | 70 | 361.8 | 7 | 3 of 3 | the first seconds of visits whose head reaches the port later |

- **b** asks per bout, where there is no gap (above), and labels real behavior.
- **b50** misses the wrong-spot visits: the spot is 44 to 48 cm away, inside the reach of
  a turned-around body.
- **c** catches only the frozen tracker, and needs a run length fitted to it.
- **d1 and d2** read one decode sample at the first poke-in, which lags the poke in some
  real visits (5 of d1's visits, 20 events, have the head reach the port later). Of d1's and d2's 70 visits, 48 lie wholly before the first position sample
  and hold no analyzed time. d2 labels the same events as this rule but needs a new
  sample-level rule and its own distance.

## What the label cannot repair

The label serves the events and the time inside the visit: once active, they leave the
analyses. It does not repair the decode. The decoders read the wrong position in these
visits: the Local state was placed at the tracked position, so an event there may be a
local event read as non-local; the speed was 0 in the frozen visit (it passed the
immobility rule) and jumped where the spot came and went; and the encoding model was
fitted with these seconds. Only a re-decode with a corrected position (the beam gives the
head's true place, the port) would repair them.

## Decided (the lead, 2026-12-18)

1. **The rule and its 12 cm are approved**, and the reason is active
   (`analysis_exclusions.DEFAULT_ACTIVE_REASONS`).
2. **An event in a labeled visit is in no event history**: it does not stay a past event
   of the later events of its visit (`head_never_at_port` is not one of
   `analysis_exclusions.KEPT_IN_HISTORY_REASONS`), as with lost tracking.
3. **These visits are left out of the encoding model at the next re-decode.** No code does
   this today for any analysis-only reason: the decode's encoding mask
   (`event_definition/decode_masks.py`, `is_training`) leaves out the artifact mask and,
   for the no-ripple decode, the SWR inventory only, and the decodes never read the
   analysis-only intervals (`tests/repository/test_analysis_only_intervals_stay_out_of_inputs.py`).
   It is a planned item, beside the lead's note for lost tracking and noise
   (`analysis_exclusions`' module docstring and
   [2026-10-09-artifact-detection.md](2026-10-09-artifact-detection.md), "The lead's
   decisions": "the next re-decode is to take the lost-tracking and noise intervals out
   of the encoding model as well"). How the decoder learns of these intervals is the
   lead's design decision for that re-decode.
4. **The one missed visit is left unlabeled** (chimi20200221_06_r3, visit 2, no analyzed
   event): no second clause.

## Before the rebuild

The branch is not to be merged before the tables and runs are rebuilt with a new run of
analysis-only intervals pinned. Checked on 2026-12-18 against the stored outputs, with
this branch's code:

- the pinned intervals run (`6637f4dcb641`) reads as stale: its record holds no
  `visit_rules.head_at_port_max_cm`, and it holds no `head_never_at_port` interval;
- every canonical table reads as stale (its record holds no
  `exclusion_reach_s.head_never_at_port`), and its `analysis_exclusions` labels lack the
  reason, so the 7 events of the labeled visits would stay selected until the tables are
  rebuilt;
- the pinned rate, content and mPFC series runs read as stale (also
  `selection.active_reasons` now names the reason), so their values read as pending and
  `make release-check` fails while the manuscript cites them. Their fit headers are still
  read (their stored settings name the five reasons they used); a new stage added to one
  of these runs would be made under other rules than its plan's.

## The brief errors inside tracked visits

Asked for by the lead on 2026-12-18 after the video check: how often does the tracked
head go to a false place for a short time, in a visit that is otherwise tracked? Measured
in a scratch study on all 238 epochs (not in the repository; the numbers below are
diagnostics of that study, not reported values).

**The mechanism.** On chimi's days there are places fixed in the camera image where the
tracker reads an LED that is not on the animal: one about 47 cm from port 1, found on
four days, and one about 49 cm from port 4, found on two. The tracked head jumps there
and back, or sits there, or (where the frames between are filled in) glides between the
animal and the place. No other animal has such a place.

**The measure.** Each camera frame of the tracked head is called wrong when it is 15 cm
or more from both LED readings of the frame, when it is at a false place in a frame whose
LEDs are 20 cm or more apart or that is filled in, or when a beam is broken at a port and
the head is 15 cm or more from it in a stretch entered or left by a step of 200 cm/s or
more. A wrong stretch is a run of wrong frames with the filled-in frames that touch it.
A first measure by excursions ("leaves a place and returns within 3 s") was dropped: the
video showed that 17 of 27 such excursions were the tracker's return to the animal.

**The video check** (the coordinating session, 44 fixed cases, an assistant's reading of
frames): every sampled wrong run of chimi's shows the tracked head off the animal; the one
sampled run of peanut's does not (the head is on the animal); 8 of 8 runs called correct
are; of 12 undecided runs next to a wrong one, 6 are wrong on video (filled-in frames
between the animal and a false place), which is why the stretch takes the filled-in frames
that touch it.

**The size.** 28 wrong stretches, 53 s in all, 45 s of them chimi's (33 s of wrong frames,
20 s of filled-in frames beside them). In analyzed visit time: 25 s, of which 7 s remain
once `head_never_at_port` is active, 5 s of those in the one visit the rule misses
(chimi20200221_06_r3, visit 2). Four analyzed events overlap a wrong stretch, all in
visits the rule labels: with the rule active, no analyzed event overlaps one. No poke bout
that rule 1 ignores holds a wrong frame, so no visit's end moves.

**What it does not cover.** A stretch with no wrong frame at all (a long filled-in or
frozen stretch far from any false place) is not found by this measure; inside visits the
lost-tracking rule labels the long ones. The epochs tracked by DeepLabCut can be called
wrong only by the beam.

## Decided on the brief errors (the lead, 2026-12-18)

1. **No rule for the brief errors.** They stay unlabeled.
2. **The next re-decode leaves the wrong stretches out of the encoding model too**, with
   the visits `head_never_at_port` labels ("Decided" above, item 3): the same planned item
   and the same open design question, how the decoder learns of them.
