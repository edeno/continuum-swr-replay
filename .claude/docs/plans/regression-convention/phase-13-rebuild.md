# Phase 13 — The rebuild: the tables as one set, then every fit, figure and summary

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

State: preparation only (the lead, 2026-12-03: "I'm okay with preparing the rebuild in parallel but I would like to
keep iterating here on content and rate and mpfc in the other session to get to a place where the figures are more
certain"). Until the rebuild every rate, content and mPFC run is a draft on the present tables, and its reported
values stay pending.

This page is the one work list of the rebuild. The decisions are rows of
[phase-5c-rate-series.md](phase-5c-rate-series.md) (D44 to D55) and
[phase-6c-content-series.md](phase-6c-content-series.md) (C14); this page points at them and does not repeat
their reasons.

## What needs the lead's yes, each time

Preparation is code, tests, and trial runs into trial folders. Each of these is a separate step that needs the
lead's explicit yes: regenerating a shared table; decoding a session again; replacing a stored output that another
session reads; any merge into master. Before any of them: a backup of what is replaced, and a notice to the
sessions that read it (Figure 2, Figure 3, mPFC).

## What the rebuild carries

| # | Change | Decision | Code today |
|---|---|---|---|
| 1 | Events over the lab's whole interval (the loader fix; schema stamp v6) | approved 2026-11-30; held, because the stamp makes code refuse the present tables | `origin/loader-events-whole-interval` |
| 2 | The non-local event minimum is 8 samples (15 ms); an event's id is made from its session and its first sample, so every event id changes | D9 (2026-10-18) | `origin/event-minimum-8-samples` |
| 3 | The Carey detector with the theta gate and one ripple channel | D10; 2026-11-30 | `origin/carey-theta-gate` |
| 4 | The first-exposure sessions leave the whole paper: 242 to 238 epochs | D44 | the register on `content-series`; master does not have it |
| 5 | Two artifact rules for sustained low-amplitude noise (the reference electrode's spike-band level; rule N2) | D45, D47, D48 | none; sizing scripts only |
| 6 | chimi 2020-02-23 tetrodes 1, 3, 7 and 8 out of that day's decode | D48 | none |
| 7 | No full decode: a stored decode is kept when its own mask and tetrodes are unchanged | D54 | none (`decode_masks.require_saved_decode_masks` refuses today) |
| 8 | One selection of the events the paper analyzes, as a column of the canonical event table, read by Figures 2 and 3, the summaries and both series | D55 | the read-time form is on `events-shared-selection` (a stopgap) |
| 9 | The content rows take value and uncertainty by well visit, as the rate series does | found 2026-12-02 (one visit differs today) | none; smallest form is in the content runner |
| 10 | The model tables of the day: uncertainty out of the main model | C14, D53 | `content-no-uncertainty` |
| 11 | Position is tracked again (DLC) before the next decode: bad tracking enters the decoder's encoding model. 17 analyzed epochs already use DLC position (the model `fix_tracking_ELD`, 2025-08-14; none of its training videos is peanut's). Gaps in the camera's frames cannot be tracked again and need a mask (39 of the 264 s flagged in the 238 epochs) | the lead, 2026-12-04 08:06, as the mPFC session reported it: "I would like to retrack before the next time we redecode" | none; the measure of bad tracking is on `tracking-quality` (`.claude/research/2026-12-04-tracking-quality/`). Running DLC writes to the lab database: the lead's step |

The three branches of rows 1 to 3 merge cleanly into master and with three small conflicts into `content-series`
(`docs/README.md`; one row of `docs/figure-pipeline.md`, "14 to 100 ms" becomes "16 to 100 ms"; one file that
`content-series` deleted); their targeted tests pass (inventory of 2026-12-03).

## Temporary until the rebuild

These exist only because the present tables still hold 242 sessions. They are deleted at the rebuild:

- rows of sessions that are in the tables and not in the register are dropped at read time;
- "counted by the rate design" is worked out at read time;
- stored outputs made over 242 sessions are filtered at read time, and a value built that way is pending.

After the rebuild a table that holds a session outside the cohort is refused, not filtered.

## The order of regeneration

Costs are those recorded by the last runs (sums are worker seconds unless said).

1. The artifact run with the new rules (about 31 minutes of wall time), then the SWR inventory (it is normalized
   with the artifact mask).
2. The decodes of the changed sessions only (D54). For scale: the last full decode was 49 GPU-hours for the main
   decodes and 35 for the second set, 470 to 656 s per epoch.
3. The frames of every session from the stored decodes (the event rule's stamp changes with row 2), the session
   cache, Carey, the memoryless run (1 h 23 min on 7 cards).
4. The table set as one: the stop table, the belief table, the five event tables, the second set's tables (hours).
5. The inventory comparison and the event features (45.7 hours summed over 16 workers).
6. The Part 2 measures (state evidence 94 hours summed; restriction scores 113 card-hours; tetrode holdout 107
   card-hours; the others are small or not recorded).
7. The rate, content and mPFC series; the older refits.
8. The five summaries, the macros, the figures.

Not affected: Figures 1 and S1, the survey summary, the simulated sweeps of the detection summary.

Disk: the decodes are about 1.4 T (not replaced under D54, except the changed sessions); the canonical tables
1.8 G; 63 T were free on 2026-12-03. Old outputs are kept until the new ones pass the comparison.

## Tasks of the preparation

- An integration branch from `content-series` with rows 1 to 3 merged.
- Rows 5 and 6: the two rules in `analysis/detection/artifacts/`, the tetrode exclusion in the spike loader,
  tests on senor 2020-11-02 10_r5 and chimi 2020-02-23, a trial of the artifact and SWR runs into a trial folder.
- Row 7: the resume check compares the session's own mask and tetrode set; a test that an unchanged session is
  kept and a changed one refused.
- Row 8: the event table's column, and the removal of the temporary read-time paths.
- Row 9: the content rows' belief by well visit.
- A trial of the table set on 10 epochs into a trial folder, compared with the present tables.
- The run book: the old one
  (`.claude/research/2026-11-30-event-minimum-8-samples/RUNBOOK.md` in the main checkout, not tracked) assumed no
  new decode and 242 sessions; it is written again from this page before the first real step.

## Open questions for the lead

Asked one at a time, when the preparation reaches them:

1. Does the tetrode exclusion of row 6 apply only to the decode, or everywhere that day's marks are read (the
   artifact detector's spike lines, the memoryless run, the tetrode holdout)? Recommendation: everywhere.
2. Is the unmerged supplement branch of Figure 2 (`supp-figure02-detector-matrix`) merged before the rebuild, so
   that its figure is drawn once? Recommendation: yes.
3. How long are the old outputs kept after the comparison passes?
4. Row 11 and row 7 pull against each other: row 7 keeps a stored decode whose mask and tetrodes are unchanged,
   and a new position changes every epoch's encoding model. Which epochs are tracked again and decoded again:
   all, or only the epochs with flagged tracking (38 of 238, none above 14 s)? Not asked yet.
5. The well-visit rule, from the studies of 2026-12-04 (the mPFC session's branches `long-visits`,
   `turned-around-pokes`, `visit-excursions`, `tracking-quality`; this session's deletion refits). None is decided.
   The lead parked them on 2026-12-04 ("lets make this a future thing to do on a branch", as the mPFC session
   reports it): the rules, their diagnostic numbers, the lead's decisions so far and the points still open are one
   plan, `.claude/docs/plans/visit-and-tracking-rules/PLAN.md` on the branch `visit-and-tracking-rules` (the mPFC
   session's; research scripts and tables only). The series merge with the present visit definition.
   Each changes `prepare_data.well_visit_times` or the analyzed time, so each is a rebuild item once decided:
   - a cap on the time since arrival (20 s or 60 s; the rate fits of chimi and j16 move the same under both,
     the content fit of chimi about half as much under 60 s; diagnostic refits);
   - a visit does not end on a beam break made by a rat that has turned around (221 bouts, 96 visit ends, 881 s);
   - time more than 50 cm away from the well is not in the visit (18 excursions, 380 s);
   - analyzed time ends at the last poke-out (the lab's interval runs to the recording's end in 239 of 242
     epochs: 1,976 s after the last poke-out in all, up to 120 s in one epoch);
   - a mask of the time with bad tracking (48 in-visit events start in it: 45 No SWR, 3 SWR).
