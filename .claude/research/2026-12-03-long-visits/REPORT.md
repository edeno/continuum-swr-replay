# Long well visits: what they are, where they occur, what a rule would remove

2026-12-03. Read-only analysis; no model fit, no GPU, nothing written outside this folder (scripts here;
tables in `tables/`, plots in `plots/`; `per_epoch/` holds untracked intermediates). These are diagnostics,
not reported numbers: none is in `paper/reported/`. Asked by the lead (2026-12-03 17:42): "Tell me more about
when and where the long visits occur. Whether the animal actually stays there, if they are the result of our
rules. I need a deeper analysis".

Coverage: the 242 epochs the canonical tables hold (238 of the present register plus 4 first-exposure epochs,
flagged); `peanut20201124_02_r1` has no cache entry.

## The answer

- **Long visits are rare and come mostly from two animals' first days.** Of 44,592 visits, 122 last more than
  20 s and 26 more than 60 s: chimi 62 and 14, j16 38 and 8, peanut 11 and 1, senor 8 and 3, wilbur 3 and 0.
  All six visits over 300 s (342 to 1,267 s) are at well 0 on chimi 2020-02-13/14 or j16 2021-07-06, the
  first two or three recording days, in long epochs (epochs with a visit over 60 s last a median 38 min,
  against 19 min for epochs with no visit over 20 s), near those epochs' ends.
- **Our visit rule makes them possible, but most of their time is real time at the well.** A visit runs from
  the first poke-in to the final poke-out at one well, and every poke at that well before a poke at another
  well joins the same visit, however long the gap. Every visit over 20 s is made of several poke bouts
  (median 8); the median longest gap between bouts is 20 s, the longest 978 s. In most of them the animal
  stays within 10 cm of the well (projected position). In 29 of the 122 (17 % of their time) it spends at
  least a quarter of the visit more than 10 cm away, sometimes 70-90 cm away for 1-2 min, then comes back to
  poke the same well. A missing poke-out, the epoch's end, excluded (artifact) time and DIO glitches create
  none of them.
- **By the published candidate-sleep criterion almost none of it is sleep, but the criterion is fragile
  here.** Head speed goes above 4 cm/s every few seconds to tens of seconds, even in the 1,000-s visits.
  Cohort-wide, 180 s of the 132,514 immobile in-visit seconds come 60 s or more after the last movement
  (Kay et al. 2016), all in 5 visits; 883 s come more than 20 s after it. These numbers depend strongly on
  how a movement is defined (section G). Delta power and sleep scoring are not available.
- **Replay does not stop in them.** Non-local events and SWRs come at the same or a higher rate per second
  as in ordinary visits (in the 1,032-s visit of j16 2021-07-06: 0.68 events/s against 0.38/s in the rest of
  that day's visits; 659 of that day's 1,831 events). Visits over 20 s hold 5.9 % of the analyzed immobile
  in-visit time, 8.1 % of the non-local events with SWR, 11.5 % of those without, 7.0 % of the SWRs; for
  chimi 15 %, 20 % and 27 %; on chimi 2020-02-14, 58 % of the time and 63 % of the events.

## What was read (and how)

- Visits: the session cache's port experiences (`prepare_data.cached_port_experiences`), 242 epochs.
- Per 2 ms bin: the decode frame through `analyzed_time.read_dot_with_swr_source` (the analysis read): the
  kept SWR labels, `in_excluded_time`, `head_speed`, head and projected position, MUA z, theta-power z.
- Events and stops: the canonical `event_table` and `stop_table`, visit context `in_visit` or
  `spans_visit_end`.
- Checks: per-epoch in-visit seconds and SWR counts agree exactly between the per-visit and per-epoch
  passes; all 69,200 selected events start inside a cached visit; cached arrival, departure and bout count
  equal the raw DIO for all 122 long visits.
- Spyglass, read-only: the `DIOEvents` Poke channels through `data_loaders.events._load_dio_event_type`
  (a `fetch_nwb`), each of 25 NWB files once, over the window of its visits over 20 s (`read_pokes.py`).
  Nothing was inserted, populated, deleted or exported.
- Movement: a 2 ms bin with `head_speed` >= 4 cm/s (the Spyglass DLC position speed, linearly interpolated
  onto the decode grid, no further smoothing). "Time since the last movement" is the bin's time minus the
  time of the latest movement bin (before an epoch's first movement, from the frame's start). Position is
  interpolated across tracking loss upstream, so tracking loss is invisible here.

## A. How a visit is built, and what can make it long (`tables/A_mechanisms_by_span.csv`)

`data_loaders/trials.py`: `get_poke_in_poke_out_times` merges only DIO fragments that touch;
`_collapse_physical_pokes_to_port_experiences` (and `make_well_visits_df`) joins every run of consecutive
pokes at one port into one visit, with no time or position limit. Arrival is the first poke-in, departure
the final poke-out.

| Mechanism | Code allows it? | Data |
|---|---|---|
| Re-pokes at one well merged | yes, any gap | every visit over 20 s has >= 2 bouts (median 8; 12 for visits over 60 s); median longest gap 20 s, max 978 s |
| Leave the well and return to it without poking elsewhere | yes; position is not used | >= 2 s beyond 10 cm: 42 % of 20-60 s visits, 65 % of visits over 60 s, 0.04-0.2 % of visits under 10 s; at least 25 % of the span away: 29 of 122 |
| Missing poke-out closed by the epoch's end | yes | no long visit; 70 short visits end within 2 s of the frame's end |
| DIO glitch | possible | none found; one continuous 365-s beam break (the j16 1,032-s visit), with the animal at the well |
| Spans excluded time | yes | 0 of 122 long visits; 554 shorter visits |

## B. How long (`tables/B_*.csv`, `plots/B_visit_span_distribution.png`)

Seconds.

| | visits | median | 90 % | 99 % | 99.9 % | max | >10 | >20 | >30 | >60 | >120 | >300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 44,592 | 3.1 | 6.7 | 11.6 | 43.7 | 1,267 | 730 | 122 | 72 | 26 | 14 | 6 |
| chimi | 9,145 | 3.9 | 6.6 | 14.2 | 108 | 1,267 | 179 | 62 | 31 | 14 | 8 | 5 |
| j16 | 10,451 | 3.7 | 7.3 | 13.5 | 57.3 | 1,033 | 285 | 38 | 24 | 8 | 3 | 1 |
| peanut | 7,930 | 2.0 | 6.8 | 10.3 | 28.3 | 152 | 93 | 11 | 8 | 1 | 1 | 0 |
| senor | 8,897 | 2.1 | 6.0 | 9.3 | 17.6 | 140 | 49 | 8 | 6 | 3 | 2 | 0 |
| wilbur | 8,169 | 3.3 | 6.6 | 10.9 | 16.6 | 42 | 124 | 3 | 3 | 0 | 0 | 0 |

Rewarded visits: median 5.4 s; omissions: 0.9 s; 60 rewarded visits and 62 omissions last over 20 s. The
survival curve falls steeply from 5 to about 12 s (rewarded visits end), its slope changes at about
15-20 s, and a smooth heavy tail runs from there to 1,267 s with no gap. The bend at 15-20 s is the only
natural break; it marks where drinking ends.

## C. When and where (`tables/C_*.csv`, `plots/C_when_long_visits.png`)

- Training day (from each animal's first recorded day), visits over 60 s: chimi 14 of 14 on days 2-3; j16
  7 of 8 on days 1-3, one on day 7; peanut one on day 5; senor three on days 6, 8 and 10. Visits over 20 s
  per 1,000 visits fall from 45-59 to 0-3 after day 3 for chimi, from 6-11 to 0-3 for j16.
- Epoch: 56 epochs have a visit over 20 s. The 6 longest visits lie in the last 13 visits of their epoch,
  with 57-1,584 s of recording after them. Over all visits over 20 s, arrival comes at a median 52 % of the
  epoch; 4 are the epoch's last visit and 3 its first.
- Well: well 0 has 53 of the 122, including all six over 300 s.
- Outcome and context, long visits against all visits: rewarded 49 % against 47 %; previous visit rewarded
  38 % against 47 %; at or after a run of 3 or more omissions 21 % against 18 %; next trip changes patch
  11 % against 6 %.
- Clustering: 23 pairs of long visits are within two visits of each other; chimi 2020-02-14 04_r2 has 11
  visits over 20 s among its last 14.

## D. What the animal does (`tables/C_D_visits_over_20s.csv`, `tables/D_*.csv`, `plots/D_visit_*.png`)

All 122 visits over 20 s; 32 plots (all 26 over 60 s, plus 2 per class among the 20-60 s visits, seed
20261203): distance from the well, head speed, time since the last movement, pokes and events.

Classes, applied in this order: (4) artifact: ends within 2 s of the epoch's end, or more than half
excluded; (3) left and came back: projected position more than 10 cm from the well node for at least 25 %
of the span; (1) immobile at the well: speed below 4 cm/s for at least 80 % of the span; (2) at the well,
moving: everything else.

| Class | n > 20 s | span s (share) | n > 60 s | span s | beam broken (median) |
|---|---|---|---|---|---|
| 1 immobile at the well | 16 | 4,753 (44 %) | 5 | 4,393 | 35 % |
| 2 at the well, moving | 77 | 4,240 (39 %) | 13 | 2,216 | 15 % |
| 3 left and came back to the same well | 29 | 1,833 (17 %) | 8 | 1,063 | 15 % |
| 4 artifact | 0 | 0 | 0 | 0 | |

- j16 2021-07-06 12_r6, visit 129 (1,033 s): after one 70 cm excursion in the first 30 s, the animal stays
  at well 0; the beam is broken 82 % of the time (one bout lasts 365 s); immobile 94 % of the time, still
  stretches of up to 113 s; events and SWRs continue throughout.
- chimi 2020-02-13 06_r3 (1,267 s): at well 0, pokes only in the first and last minutes (a 978-s gap);
  moves its head often; longest still stretch 68 s.
- j16 2021-07-07 16_r8, visit 70 (165 s) and senor 2020-11-05 04_r2, visit 86 (93 s): pokes, walks 20-90 cm
  away, sits there about 70 s, comes back and pokes the same well: the rule counts the time away as in the
  visit.

## E. What the analyses see of them (`tables/E_*.csv`)

No long visit contains excluded time. 72 % of the time in visits over 20 s is immobile (7,800 of 10,826 s).
Their share of everything that starts in a visit:

| | immobile s | NL + SWR | NL no SWR | SWR | stops |
|---|---|---|---|---|---|
| all, visits > 20 s | 5.9 % | 8.1 % | 11.5 % | 7.0 % | 8.0 % |
| all, visits > 60 s | 4.4 % | 6.8 % | 9.0 % | 5.8 % | 5.2 % |
| chimi, > 20 s | 15.4 % | 19.6 % | 27.0 % | 16.1 % | 25.3 % |
| j16, > 20 s | 6.5 % | 8.0 % | 9.5 % | 8.2 % | 5.0 % |
| peanut / senor / wilbur, > 20 s | 2.0 / 1.8 / 0.2 % | 2.2 / 0.9 / 0.0 % | 2.7 / 1.2 / 0.3 % | | |

Affected days (`E_affected_days.csv`): visits over 20 s hold 58 % of the immobile time on chimi 2020-02-14,
40 % on 2020-02-13, 16 % on 2020-02-12 (first exposure), 24 % on j16 2021-07-06; 7 % or less on every other
day. Rate against time since arrival: non-local events without SWR rise from 0.43/s at 5-10 s to
0.55-0.62/s from 20 s on; the SWR-linked rate dips to 0.16/s at 10-20 s, then rises to 0.44/s beyond 300 s.

## F. Is it a different state? (`tables/F_*.csv`, `plots/F_rates_by_time_since_movement_and_arrival.png`)

Immobile analyzed in-visit time, by time since the last movement:

| | 0-2 s | 2-7 | 7-20 | 20-60 | 60+ |
|---|---|---|---|---|---|
| seconds | 75,289 | 54,130 | 2,212 | 703 | 180 |
| NL events / s | 0.35 | 0.75 | 0.79 | 0.98 | 0.65 |
| SWR / s | 0.19 | 0.43 | 0.38 | 0.55 | 0.56 |
| MUA z (mean) | -0.56 | -0.58 | -0.38 | -0.14 | +0.07 |
| theta power z (mean) | -0.57 | -0.23 | -0.21 | -0.12 | -0.28 |

The 20-60 s and 60+ s bins come from 12 and 5 epochs, nearly all chimi and j16. The mPFC population rate
(11 mPFC days) is flat across the bins. Not available without new LFP work: delta power, the theta/delta
ratio, sleep scoring.

## G. What each candidate rule removes (`tables/G_rule_removals.csv`: pooled, per animal, per day)

Base, everything that starts in a visit: 132,514 immobile s, 31,465 non-local events with SWR, 37,735
without, 38,904 SWRs, 93,302 stops, 44,592 visits.

| Rule | immobile s | NL + SWR | NL no SWR | SWR | visits touched | stops touched / wholly removed |
|---|---|---|---|---|---|---|
| (i) > 60 s since movement | 180 (0.1 %) | 63 (0.2 %) | 54 (0.1 %) | 100 (0.3 %) | 5 | 10 / 0 |
| (ii) > 20 s since movement | 883 (0.7 %) | 425 (1.4 %) | 382 (1.0 %) | 485 (1.2 %) | 13 | 35 / 0 |
| (iii) > 7 s since movement | 3,095 (2.3 %) | 1,168 (3.7 %) | 1,384 (3.7 %) | 1,333 (3.4 %) | 1,212 | 1,319 / 0 |
| (iv) > 10 s after arrival | 7,901 (6.0 %) | 2,481 (7.9 %) | 4,318 (11.4 %) | 2,681 (6.9 %) | 730 | 8,168 / 7,680 |
| (iv) > 20 s after arrival | 6,226 (4.7 %) | 2,207 (7.0 %) | 3,553 (9.4 %) | 2,327 (6.0 %) | 122 | 5,516 / 5,449 |
| (iv) > 30 s after arrival | 5,690 (4.3 %) | 2,091 (6.6 %) | 3,223 (8.5 %) | 2,186 (5.6 %) | 72 | 4,710 / 4,665 |
| (iv) > 60 s after arrival | 4,808 (3.6 %) | 1,875 (6.0 %) | 2,743 (7.3 %) | 1,939 (5.0 %) | 26 | 3,542 / 3,525 |
| (v) whole visits > 20 s | 7,800 (5.9 %) | 2,536 (8.1 %) | 4,325 (11.5 %) | 2,724 (7.0 %) | 122 | 7,489 / 7,489 |
| (v) whole visits > 60 s | 5,847 (4.4 %) | 2,147 (6.8 %) | 3,386 (9.0 %) | 2,238 (5.8 %) | 26 | 4,815 / 4,815 |
| (v) whole visits > 120 s | 5,213 (3.9 %) | 2,015 (6.4 %) | 3,007 (8.0 %) | 2,077 (5.3 %) | 14 | 3,985 / 3,985 |

- Rules (iv) and (v) fall mostly on chimi and j16: under (v) > 60 s the share of non-local events without
  SWR removed is 22 % for chimi, 7 % for j16, 1 % for peanut and senor, 0 % for wilbur; chimi 2020-02-14
  alone loses 43-58 % of its immobile time under (iv) > 20 s or (v).
- Rules (i)-(iii) are one rule at three thresholds; (iii) trims stillness inside ordinary visits (1,212
  visits, all five animals).
- Rules (i) and (ii) depend on how a movement is defined (`G_tslm_sensitivity_long_visits.csv`): with a
  movement that must last one sample (the base), 0.25 s, 0.5 s or 1 s, the time more than 60 s since
  movement is 180, 503, 1,260 or 2,738 s, and more than 20 s since movement 883, 1,428, 2,257 or 4,357 s.
  Kay et al.'s speed signal and smoothing would have to be matched before using their criterion.
- Where a rule would have to be applied: visit time reaches the analyses by two routes, both from
  `prepare_data.well_visit_times` / `cached_port_experiences`: the per-event and per-stop labels
  (`select_visit_context`, `STARTS_IN_WELL_VISIT`, `select_events_in`; about 20 `src/` modules and 15
  scripts) and the per-bin `in_well_visit` mask (about 22 `src/` modules and 17 scripts). Two single places:
  as extra excluded intervals (`analyzed_time.excluded_intervals`: every table already honors excluded
  time, but "excluded" would then mean more than "artifact", and it widens every interval by 0.3 s), or as
  a split or cap of the visits themselves in `well_visit_times` (changes the visit labels; needs the atomic
  rebuild of the tables).

## Confirmed, hypotheses, unknown

- Confirmed: the counts and distribution (B); the concentration in chimi and j16 on days 1-3, in long
  epochs, at well 0 (C); every long visit is a merge of several poke bouts (A); no long visit is an artifact
  of the recording or of the rules' edges (A, D); event and SWR rates are not lower in long visits (E, F);
  the removal tables (G). Rechecked by the session lead from the mPFC day file: the 1,032-s visit holds 659
  of j16 2021-07-06's 1,831 non-local events, 0.68/s against 0.38/s in the rest of the day.
- Hypotheses: the long epochs and long visits are disengagement late in early sessions (fewer visits than
  the protocol's trials, the visits' place near the epoch's end); the session logs would settle it. Why
  well 0: unknown.
- Unknown: whether the long still stretches are sleep (no delta or EMG); tracking loss (position is
  interpolated upstream); how much the class thresholds (25 % away, 80 % immobile) move the class shares.

## Rules the evidence makes most defensible

1. Split a visit when the animal leaves the well (projected position more than 10 cm away for more than a
   few seconds), or when the gap between bouts exceeds X s: removes the part the rule makes up (class 3,
   17 % of long-visit time), keeps real time at the well; changes the visit definition (tables rebuilt).
2. Cap the visit clock (rule iv, at 20 or 60 s after arrival): keeps each visit's first seconds, removes
   the disengaged tail, the same for every animal; on chimi's first days it removes 40-58 % of the time.
3. Drop whole visits over 60 s (or 120 s) (rule v): removes the end-of-session sits (26 visits), leaves
   every ordinary visit intact.

The candidate-sleep rule (i) removes almost nothing, so it does not deal with long visits. What would decide
between them: whether the models ask about engaged foraging (rule 2 or 3, with 1) or about any rest at a
well (rule 1 only); whether the results change when the six chimi and j16 days are left out; the session
logs.
