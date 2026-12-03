# mPFC series: correctness review of the rows, the model table and design, the readings and the statistics

Date: 2026-12-02. Branch `mpfc-review-family` at d2f1db1c4. Reviewer: an independent agent, read-only on the code.
Scope: `mpfc_rows.py`, `data_loaders/spikes.py` (`get_pfc_units`, `_pfc_sorting_files`), `mpfc_series.py`,
`mpfc_series_statistics.py` and their tests; the plan `phase-8c-mpfc-series.md` and `docs/mpfc_series.md` as the
reference. Every number below is from a synthetic day (`tests/analysis/replay_models/mpfc/mpfc_days.py`); no real
data, database or `Processed-Data` was read. Scratch scripts are in
`.claude/research/2026-12-02-mpfc-review/` (E1 to E6), run with the command of the review brief.

## Findings, most severe first

### F1. A cell silent in one epoch gets NaN simple values with no reason, and the day summary of simple values then fails (silent failure, then a refusal)

`mpfc_series.py:2774-2775` (`simple_values`): `estimate = float(c @ fit.beta[b])`, `se = sqrt(c @ cov @ c)` over the
whole coefficient vector. For a cell silent in an epoch the fitter returns that epoch's baseline coefficient and its
covariance row and column as NaN (`responses.Inactive`, by design, `SILENT_EPOCH`). `0 * NaN` is NaN, so `rew` and
every well level of that cell are NaN while `why_no_value` is `""`. `mpfc_series_statistics.cell_values_by_day`
then raises (`_cell_reasons`: "a cell without a value has no reason"), so the day's `simple_values__by_day`, and
with it the summary over animals, is not made for any cell of that day.

- Input: synthetic day (seed 31, 2 epochs, 4 cells), cell 2's counts set to 0 in epoch 2, `Q-kinds on B5` at held
  penalties.
- Output: REPRODUCED (`e1_silent_epoch_simple_values.py`): cell 2's 7 simple values NaN with empty
  `why_no_value`; its kernel curves (98/98) and clock curves (110/110) have values, because `simultaneous_band`
  restricts to the columns the curve uses; `cell_values_by_day` raised `ValueError`.
- The lead's decision M11 says a cell silent in one epoch is still fitted; the plan's own count says it happens
  (509 to 511 units per epoch of one day). So on real data this hits every day that has such a cell and a model
  with `rew` or `well` (B2 onwards on the full base).
- Settles it: compute the contrast on the used columns only (as `simultaneous_band` does) and add a silent-epoch
  cell to `test_the_simple_values_read_rew_and_the_well_levels`.

### F2. The support rule is judged on the day's shared design, not per cell: a cell whose rows hold none of a kernel's events gets a "value" of exactly zero with an enormous band, counts as a non-responding cell, and blows up the day's noise floor (wrong result, silent)

`mpfc_series.py:1409` (`_kernel_support` on `prepared.unit`, all rows), with `_inactive_epochs` (`:1634`)
removing a silent epoch's rows per cell afterwards. If a kernel's events reach rows only in epochs in which a cell is
silent, the kernel's columns are zero on every row of that cell's fit. Its coefficients are then fixed by the
penalty alone. The search put that cell's log penalty at the LOWER bound (-10; `at_boundary` and `in_null_space`
True), the estimate is 0 at every lag, the standard error is about 1,900. Nothing says "no data for this kernel".

- Input: synthetic day (seed 41), `E_lfp_only` events kept only in epoch 2, a planted bump on them, cell 3 silent in
  epoch 2; model `session + s(lag, by = E_lfp_only)`.
- Output: REPRODUCED (`e3_kernel_support_silent_epoch.py`): `left_out` is empty; cell 3 `rho = -10`,
  `in_null_space = True`, edf 0, `max|estimate| = 0`, `max se = 1911`, `why_no_value = ""`. `responding_cells`
  calls it `"none"` and `responding_share_by_day` counts it in the denominator (0.75 with 4 cells, where 3 of 3
  cells with data respond). `cell_sd_by_day`: SD 0.17, noise floor 735 (0.155 without cell 3), because the floor is
  `sqrt(mean(se^2))` and one cell dominates. `peak_times`: peak 0 at -0.24 s (the first grid point on a tie),
  `peak_sign` 0.
- Also contradicts `docs/mpfc_series.md` ("a curve shrunk to its null space ... the search moves it to the upper
  bound", "a flat kernel has a narrow band at zero"): here `in_null_space` is True at the lower bound with a huge
  band.
- How often on real data: needs all of a kernel's reach in a cell's silent epochs (rare for the large sets), but
  the same mechanism with "few" visits in the cell's active epochs makes weakly identified kernels with large
  bands; and any single cell with a large `se` dominates `sqrt(mean(se^2))`. Not measured on real data.
- Settles it: per cell, the support of each kernel on the cell's active rows (or: a kernel whose columns are zero on
  all of a cell's active rows gets `why_no_value`); a test with this day. Consider a robust floor (median of `se^2`)
  or reporting the floor's spread.

### F3. A weighted kernel's centering mean is taken over a different set of events than the kernel is built on (differs from what the reading claims)

`mpfc_series.py:866` (`centered_weights`, `over = use`), called from `kernel_columns` (`:914`) with
`events = prepared.events`, which is `day.events` unfiltered (`prepare_day`, `:1214`). The mean is over every event
of the set on the day with a finite start and weight: including the events of an epoch the support rule dropped and
events that reach no kept row. The kernel's columns use only the events that reach a kept row. The docs say the
unweighted kernel is "the response at the mean m"; it is the response at the mean over a different set.

- Input: synthetic day (8 visits per epoch), epoch 2 cut to 4 visits so `prepare_day` drops it; its events' `len`
  raised by 2.
- Output: REPRODUCED (`e6_weight_mean_set.py`): `n_events 32, n_used 32, n_reaching_a_row 16`; `weight_mean` 1.023
  against 0.012 over the events that reach a kept row.
- The simulation's truth uses the same function, so the validation cannot see it. In a fold (`among` = training
  visits' events) the same applies to training events that reach no training row.
- Effect: the unweighted kernel beside a weighted one shifts by (slope) x (difference of means); the weighted kernel
  is unaffected. On real days the difference is probably small (dropped epochs are rare; events reaching no row are
  those near excluded margins or in visits with no stop rows), but it is not counted anywhere.
- Settles it: center over the events with `n_pairs > 0` in the kept epochs (one more argument to
  `centered_weights`), or document the set and count `n_used - n_reaching_a_row` beside the reading.

### F4. A cell whose smoothness search did not converge is read like any other (fragile)

`mpfc_series.py:2522` (`_curve_table`), `:2771` (`simple_values`), and `mpfc_series_statistics.responding_cells`:
only the Newton status (`fit.status == converged`) decides whether a cell has a value. `DayFit.search.converged`
and `.reason` (REML search per cell) are recorded in the `cells` table but not carried into any curve row
(`_penalty_of` has `at_boundary`, `in_null_space` only) nor into any day summary count. A cell whose REML search
stopped early enters the mean curve, the responding share, the SD and the peaks with no flag. READ only.
Settles it: carry `search_converged` into the curve and value rows and count such cells per day.

### F5. The own history is cut at the start of every piece, so rows at a piece's start read "no recent spike" when the cell may have fired (differs from the plan's definition)

`mpfc_series.py:986-995` (`OwnHistory`: a new piece at every break of epoch, visit or bin succession) and `:1012`
(`reach = min(room, n_lags)`). The plan defines `own_spikes` as "the cell's own spikes before the bin (lags to about
150 ms)"; the code reads only spikes on earlier ROWS of the same piece. The cell's spikes in the non-row time
before a piece (before the stop's first row, in a 250 ms margin around excluded time, between two stops of one
visit) are observed but treated as absent, so the first 150 ms of each piece have a wrong covariate. With a
refractory or burst history this biases the predicted rate at piece starts, i.e. near the start of the arrival clock
and wherever stops start. Causality is correct (lag >= 1 row, the row's own count never used; verified by reading
`target = source + lag`, lag from 1). READ only; the size is not measured. The simulation draws spikes within the
same pieces, so the validation cannot see it. Settles it: on a cohort file, the share of rows within 75 rows of a
piece start; and own columns computed from the full spike train compared with the piece-cut ones. (The piece rule
is also what keeps a training row from reading held-out spikes; a full-train history would need its own answer for
the folds.)

### F6. `E_nonlocal` leaves out the "not at risk" events; `E_lfp` keeps its counterpart (differs from the plan's own reasoning; negligible size)

`mpfc_rows.py:50-58` (the non-local sets after `content_series.leave_out_not_at_risk`) against `lfp_event_sets`
(`:581`: "no SWR is left out for having no at-risk time"). The plan's R2 says the not-at-risk rule "belongs to the
exposure of the non-local event rate"; for the mPFC kernels the events are covariates, so a left-out event that
starts on a stop's first sample still sits next to rows and its kernel term is set to zero. This makes the headline
rival Q-event against Q-lfp slightly asymmetric. `docs/rate_models.md:250` puts the share of such starts at <= 0.23 %,
so the effect is negligible. READ only. Settles it: the lead's word (M1 asks for consistency with the rate models;
R2 argues the rule is exposure-only).

### F7. `E_lfp_only` is not the complement of the SWR events' ripples (fragile; counted)

`mpfc_rows.py:627` (`swr_without_non_local` with every non-local event of the epoch, in the cohort or not, and the
dropped windows). `E_lfp` = ripples overlapping some non-local event + `E_lfp_only` + ripples overlapping only a
dropped window ("unknown"). In Q-lfp-only and the joint model, ripples whose non-local event is outside the cohort
(for example one that starts before the poke-in) and the "unknown" ripples are in no kernel. The counts are in
`event_counts` (`n_swr_with_non_local`, `n_swr_no_non_local_unknown`). READ only. Not a defect if the docs say so;
`docs/mpfc_series.md` does not.

### F8. Smaller points (fragile / record only)

- `mpfc_rows.py:456-457`: the reach of excluded time is measured from the row's LEFT edge; the kernel's lag is
  measured to the row's CENTER (`kernel_pairs`). A row's kernel window can reach 1 ms into excluded time. Documented
  in the module docstring; no effect beyond 1 ms.
- `mpfc_series.py:2265`: `edf["session"]` is the number of baselines also for a cell with a silent epoch (one
  baseline is out of its fit): over by one in the record.
- `E_lfp`'s `event_id` is the epoch's `SWR_event` label (`mpfc_rows.py:631`), not unique within a day. Nothing in
  my scope keys on it across epochs; a later join on `event_id` over a day would collide.
- `data_loaders/spikes.py:423` (pre-existing, not changed by this branch): `max_curation_id` is taken over all
  sort groups of the file; a sort group whose latest curation id is lower than another group's is silently dropped
  (its units are not cells). No curation label (noise, mua) filter is applied. Whether either happens in the 11
  days needs one database read (the lead's approval is not needed for a read, but the brief forbids it here).
- `data_loaders/spikes.py:450`: the units come back "in the database's order" (`fetch_nwb`), and `cell_id` is the
  place in that list. Stable within a run because the cohort file stores the cells with `sort_group_id`/`unit_id`,
  but a second call (another run, theta modulation recomputed from the loader) could number the cells differently.
  Keying on `(sort_group_id, unit_id)` would make it robust.
- `mpfc_series.py:973-974`: B6 refuses a day whose rows differ in length by more than 1 %. If the decode's time axis
  has a gap inside an in-visit stop, or jitter, the day fails loudly at every model with the own history (loud,
  not silent; whether the axis is regular was not checked: no real data).

## Answers to the specific questions

**a. `nearest_event_lags` against `kernel_pairs`.** Both mean: the same epoch, the row's center strictly within
250 ms of the event's start (open interval). They are written with different floating expressions
(`kernel_pairs`: `center > start - h` and `center < start + h` via `searchsorted` on the centers;
`nearest_event_lags`: `start > center - h`, `start < center + h` via `searchsorted` on the starts, and
`|center - start| < h` for the lag). They agree except for pairs at exactly +/-250 ms up to rounding.
REPRODUCED (`e2_reach_rules.py`, 3,000 rows, a few hundred events): with times near 1 s, events placed at
center + 250 ms gave 10 of 3,000 rows with a different pair count, events on a 1 ms grid 5 rows; events at
center - 250 ms 0 rows. With Unix-epoch times (1.58e9 s, as Spyglass times are) 0 rows differed in all three
cases, but both rules then include pairs whose decimal lag is exactly 250 ms (largest |lag| 0.24999976 s): which
side of the boundary such a pair falls on is decided by rounding. Effect: none on the design (the basis is held at
zero at +/-250 ms, so such a pair adds about 0), but it can change `n_pairs`, a kernel's support counts by one row,
and a check row's "in reach"/"out of reach" cell. Rows whose center is off the 2 ms grid are handled the same way by
both (both use `(bin_start + bin_end) / 2`). `nearest_event_lags` reads every event with a finite start;
`kernel_pairs` as `kernel_columns` calls it also drops events without a weight, which matters only for a weighted
kernel (the checks read unweighted sets).

**b. The last bin of an epoch.** `mpfc_rows.spike_counts` (`_bin_edges`): the last bin is
`[time[-1], time[-1] + median step)` and holds every spike in it. `intervals.get_spikecount_per_time_bin` keeps only
spikes in `[time[0], time[-1]]` and puts in the last bin only spikes at exactly `time[-1]`, so spikes in
`(time[-1], time[-1] + step)` are lost. REPRODUCED (`e5_last_bin.py`): spikes at `time[-1]`, `+1 ms`, `+1.9 ms` give
3 in the mPFC function, 1 in the `intervals` one; all other bins equal; a spike on an inner edge goes to the later bin
in both. For this model nothing is lost: the rows use `spike_counts`, and the last bin is a row only if an in-visit
stop covers the epoch's last sample. `get_spikecount_per_time_bin` is used only by `plain_responses.theta_phase_modulation`
(running bins), where it can lose spikes of one bin per epoch.

**c. A cell never fitted.** No spike on any kept row: status `"no finite maximum"`, `why_not_fitted = NO_SPIKE`;
own-history columns zero on every row (models with B6): status `"design not identified"`, `OWN_ZERO`. Its `rho` row
is NaN, `at_boundary` and `in_null_space` False, `beta` and covariance NaN, search `converged` False with the
reason. Every reading gives NaN with `why_no_value = "fit not kept: <status>; <reason>"` (`DayFit.why_no_value`).
`responding_cells` gives `response = ""`, and `responding_share_by_day` counts it in `n_cells_without_value` and
its reason column, not in the denominator: it is NOT counted as "not responding". The cell that IS wrongly counted as
"not responding" is the fitted cell with no data for a kernel (F2), and a cell whose kernel is flat by REML is
counted as "none" by design (documented).

**d. The weighted kernel's centering set.** In a full-day fit the mean is over every event of the set in
`day.events` with a finite start and a finite weight, all epochs of the day (also epochs dropped by the support
rule) and also events that reach no kept row. The kernel is built on the subset that reaches a kept row. Not the
same set (F3, reproduced). In a fold it is the same rule restricted to events that start in a training visit.

## What I verified to be correct (by area)

- Rows: a row is a decode bin whose left edge lies in the rate design's in-visit stop bins, inside a visit
  (`in_stop & inside`, with a refusal if a stop bin lies outside a visit), and outside excluded time padded by
  250 ms; bins are `[time[i], time[i+1])`; clocks at the bin's center; offset `log(bin length)`; all in seconds.
  Rows of different visits, stops or epochs are never treated as adjacent: the own history breaks pieces on epoch,
  visit and bin succession; the kernels use real time (`center - start`), not row adjacency, and stay within an
  epoch.
- Spike counts: a spike on a bin edge goes to the later bin; spikes outside the epoch's axis are dropped; the dtype
  is chosen from the largest count, so no overflow at construction (256 spikes in a bin gives `uint16`); counts are
  summed in `int64` where summed (`_silent_epochs`, `n_spikes`). A unit silent in an epoch keeps its column (the
  day's list, not the epoch's).
- Lag sign: lag = row center less event start (positive after the event) in `kernel_pairs`, `kernel_columns`, the
  readings' grid and `nearest_event_lags`.
- Own history: lags 1 to 75 rows (2 to 150 ms), the row's own count never used, zero at 150 ms by the constraint.
- Kernel basis: cubic P-spline, knots every 25 ms, 23 functions, both ends held at zero by an orthonormal null-space
  basis, second-difference penalty full rank; the reading uses the same `B Z` as the design.
- Model table: every model's terms and parents match the plan's table, the joint model's terms, the variants
  (`<model> on B0` for every question model and the joint model, `Q-kinds on B5`), and their parents on the same base.
- Readings: the difference of two kernels uses `Ca - Cb` with the joint covariance; the reward effect is `rew` plus
  its curve with the joint covariance; left-out terms give NaN with `term left out`; failed fits give NaN with the
  status.
- Statistics: cells without a value are counted by reason and not dropped silently; the three response classes are
  disjoint; the day value is the plain mean over cells; days weigh once in their animal through the shared readings.
- Tests in scope pass: `test_mpfc_rows.py`, `test_mpfc_series_statistics.py`,
  `tests/repository/test_mpfc_series_mirrors_the_table.py` (36 passed); `test_mpfc_series.py` and
  `test_mpfc_mgcv.py` (102 passed, 3.5 min on 8 cores).

## Tests that assert less than their names, and behaviors without a test

- `test_a_cell_silent_in_one_epoch_is_fitted_without_that_epoch` checks the kernel curves only, not
  `simple_values` (F1) nor the per-cell support (F2).
- `test_the_sd_over_cells_is_about_its_floor_when_the_cells_are_alike` checks the identity on unbiased normal draws
  with known `se`, not on penalized fits. On fitted days with nothing planted (E4, `e4_sd_floor_nothing.py`, 3 seeds,
  20 cells, Q-event on B0) the ratio SD / floor had medians 1.27, 0.82, 1.06 over the grid (9, 11 and 14 of 20
  kernels flat): roughly near 1, no defect shown, but the identity is not exact for shrunk estimates with Bayesian
  `se` and should be checked in the validation.
- No test of a weighted kernel's mean against the events the kernel reaches (F3), nor of a search that does not
  converge reaching the readings (F4), nor of the own history at a piece start against the cell's real spikes (F5).
- No test of `nearest_event_lags` against `kernel_pairs` on the same rows and events (question a).

## Not looked at

The fitter (`analysis/regression/`, including `responses.py`, `bands.py` beyond `simultaneous_band`'s handling of
NaN columns), the simulation, the held-out comparison, the checks module beyond `nearest_event_lags`, the stored fits
and the run scripts beyond the cohort builder `_mpfc_run.real_day_rows` (read for how the epochs' inputs are built).
No real data: whether the decode time axis is regular, how many cells are silent in an epoch, how many events reach
no row, and the loader's curation-id rule on the 11 days are not measured.
