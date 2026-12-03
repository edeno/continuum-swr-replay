# mPFC series: review of the validation and assessment code (2026-12-02)

Branch `mpfc-review-assess` at `d2f1db1c4`. Scope: `mpfc_series_simulation.py`, `mpfc_series_comparison.py`,
`mpfc_series_checks.py`, `plain_responses.py`, `mpfc_series_io.py`, `scripts/replay_models/mpfc/*`, the mPFC entry of
`scripts/replay_models/rate/_rate_series_run.py`, and their tests. I read the fitter and `mpfc_series.py` only to follow
calls. Read-only on the code. The scratch scripts and their outputs are in
`.claude/research/2026-12-02-mpfc-review/`. Every experiment ran on synthetic days (`tests/.../mpfc_days.py`) on the CPU.
The 61 fast tests in scope pass (84 s). I did not run the slow tests.

## Findings, most severe first

### F1. Wrong evidence (a leak that favors the larger model): a kernel the full-day fit flattened stays flat in every fold
- Where: `mpfc_series_comparison.py:597`, where `_fold_fit` passes `parent=full_fit`. Each cell's fold search therefore
  starts at that cell's full-fit log penalties. The cause is in `regression/per_response.py:784-788`, which is outside my
  scope: the interleaved iteration gives no step to a block in its penalty's null space (`movable & ~in_null`).
- What is wrong: suppose the full-day fit, which saw the held-out rows, shrinks a cell's kernel flat (log penalty at the
  upper bound). Every fold then starts that cell flat and never moves it. So the fold's smoothness for that cell is the
  full fit's choice, which is exactly what M19 was meant to stop. The effect is one-sided. A cell whose held-out rows
  argue against the kernel gets a gain near 0 instead of the loss an independent fold search would give it. The null
  distribution of the gain loses its negative tail.
- Reproduced (`e5_start_leak.py`, output in `e5_output.txt`): nothing planted, 10 cells, seeds 31 to 35, Q-event on B0
  against B0, the default path compared with the same path whose fold search starts at mgcv's initial values.
  - Kernels flat in the full fit: they stayed flat in 140 of 140 fold fits with the default start, against 117 of 140
    with the initial start.
  - Day means of the gain per held-out spike, default: +0.00031, +0.00048, -0.00035, -0.00030, +0.00056 (mean +0.00014).
  - Day means, initial start: +0.00031, -0.00013, -0.00225, -0.00062, +0.00055 (mean -0.00043).
  - Example cells: seed 33 cell 3 was 0.0000 by default and -0.0186 from the initial start; seed 32 cell 3 was -0.00007
    and -0.0040.
  - The leak is small next to responders' gains (+0.03 to +0.13 in the docs' table). It does shift what "nothing" looks
    like, the share of positive cells, and `n_animals_positive`.
- What would settle it: start each fold's search at the cells' own initial values, or at least not at a value in the
  null space. Then rerun the M19 null check (B0 and B6, 5 or more days) and record the share of fold kernels that
  inherit flatness.

### F2. Silent failure: a fold whose search does not converge is scored at the full fit's penalties
- Where: `regression/per_response.py:838-840`, called through `fit_day` with `finish=False` (the M18 default) and
  `parent=full_fit` (`mpfc_series_comparison.py:597`).
- What is wrong: when a cell's interleaved iteration stops at the iteration limit, makes no progress, or fails, the
  answer kept is the starting point (`rho0 = where(converged_it, rho_it, rho0)`). In the held-out stage that starting
  point is the full-day fit's log penalties. The Newton fit at those penalties converges, so `fit.status` is `converged`,
  and `_score_fold` scores the cell. `DaySearch.converged` and `reason` record the failure, but no field of the score
  table carries them (`fold_search` is only the start label). A reader cannot see that the cell fell back to penalties
  that saw its held-out rows.
- Reproduced (`e1_fold_fallback.py`):
  - (a) With the iteration cut to 2 steps, all 10 cells were not converged ("iteration limit"), their log penalties were
    exactly equal to the full fit's, and every Newton status was `converged`, so all 10 would be scored.
  - (b) With the default control on 3 synthetic days (5 models, 5 folds), 0 of 600 fold searches failed to converge.
    The mechanism is real; how often it happens on real days is unknown.
- What would settle it: carry each cell's search convergence into the scores (for example `fold_search_converged` and
  its reason), and leave a non-converged fold unscored or flag it. Count such cases on the first real day.

### F3. Test gap and differs from the plan: the "timing" source (Q-kinds against Q-lfp-start) cannot be tested on the test days
- Where: `tests/analysis/replay_models/mpfc/mpfc_days.py:86-90` puts every ripple exactly 20 ms before its SWR event.
  The `lfp_truth` scenario (`mpfc_series_simulation.py:400-406`) says "Q-lfp-start must beat Q-kinds".
- What is wrong: with a constant offset, the kernel on the SWR events simply shifts by 20 ms, so the two alignments
  predict equally well. The timing comparison only measures something when the offset between an event's start and its
  ripple's start varies from event to event. No test asserts this direction, and the direction tests run only on these
  days and only on the B0 base.
- Reproduced (`e34_gains.py timing`, output in `e4_output.txt`, 6 cells all responding, B0; gain per held-out spike of
  Q-kinds against Q-lfp-start, mean over cells):

  | truth | offset | gain | cells > 0 |
  | --- | --- | --- | --- |
  | `lfp_truth` | constant | -0.0005, +0.0005 | 3/6, 4/6 |
  | `lfp_truth` | jittered (uniform -80 to +40 ms) | -0.040, -0.068 | 1/6, 2/6 |
  | `nonlocal_truth` | constant | -0.00004 | 3/6 |
  | `nonlocal_truth` | jittered | +0.0116 | 5/6 |

  With the same jitter, the headline rival kept its sign: about -0.13 to -0.20 under `lfp_truth` and +0.05 to +0.06
  under `nonlocal_truth`.
- What would settle it: give the synthetic days a per-event offset (or use real rows), and add tests of the timing
  source under both truths. Before the timing source is read on real data, measure the real spread of
  `lfp_start_s - event_start_s`.

### F4. Fragile: the mgcv comparison script turns a silent-epoch cell into NaN, and its `worst` helper hides NaN
- Where: `scripts/checks/compare_mpfc_series_to_mgcv.py:238-247` (`linear_predictor`) and the `worst` helpers at
  lines 551 and 592: `out[key] = max(out.get(key, 0.0), value)`.
- What is wrong:
  - `linear_predictor` multiplies by the NaN baseline of a silent epoch, so the cell's eta is NaN on every row,
    including the epochs where it fires.
  - `max(x, nan)` returns `x`, so any NaN difference is reported as agreement.
  - The script's synthetic day (8 to 60 Hz) has no silent cell. The M11 case is therefore never compared with mgcv, and
    the check would pass even if it were compared.
- Reproduced (`e2_silent_epoch_predictor.py`, cell 2 silent in epoch 2):
  - `expected_counts` (the checks) has 10,000 fitted rows and no NaN.
  - The script's `linear_predictor` is NaN on 20,000 of 20,000 rows, and its deviance is NaN.
  - `worst(1e-9)` followed by `worst(nan)` gives `1e-09`; `worst(nan)` alone gives `0.0`.
- What would settle it: treat a NaN baseline as excluding that epoch's rows, as the checks do; make `worst` propagate
  NaN; add a silent cell to the mgcv day.

### F5. Differs from the plan: the model-free observed responses and the theta-phase modulation are not wired into any run stage
- Where: no script calls `plain_responses.matched_windows`, `peri_event_rates`, `plain_differences` or
  `theta_phase_modulation` (grep over `scripts/` and `src/`). Plan step 7 asks for model-free observed quantities with
  their counts; M7 says "the theta phase modulation is useful, so compute it". The functions exist and are tested, but a
  run produces none of these numbers. The theta function also needs spike times and theta phase, which the cohort file
  does not hold.
- Read only.

### F6. Fragile: one name, `terms_left_out`, holds two vocabularies, and one term can be fitted and "left out" at once
- `DayFit.records()` (`mpfc_series.py:1900`) and `design_table` (`mpfc_series_io.py:353,365`) write `terms_left_out`
  keyed by design names (`k(E_swr)`, `at_well_3`, ...). The held-out scores write `terms_left_out` keyed by term keys
  (`s(lag, by = E_swr)`, `well`; `mpfc_series_comparison.py:821`).
- Within each reader the vocabulary is consistent. I found no reader in the code that misreads one for the other, so no
  wrong number follows today.
- One real inconsistency does exist. If one well's slope fails support, `design_table` reports `well` with
  `in_design: True` (the other five wells are fitted), but `DayDesign.terms_left_out["well"]` is set. The comparison then
  reports "B5 against B4" as having no gain (`TERM_NOT_FITTED`) for that session-fold, while the readings show five well
  levels.
- An outside reader of `records.jsonl` who looks up a term key will find nothing and read the term as fitted.
- Read only.

### F7. Fragile (a statistical choice worth stating): the per-spike day mean gives a cell with 2 held-out spikes the weight of a cell with 20,000
- `day_gains` takes the plain mean of `gain_nats / n_spikes` over cells (`mpfc_series_comparison.py:1233`). Low-rate
  cells have very noisy ratios. One such cell can set a day's sign: in E5, single cells reached -0.019 while most were
  within ±0.003.
- The choice is documented. I suggest reporting a median, or the summed-gain ratio, beside the mean in the validation.
- Read only.

### F8. Test gaps (tests that say more than they check, and evidence that is never shown able to fail)
- No test plants a leak to show that the held-out comparison detects it. The M19 evidence is a scratchpad script, not a
  test. Nothing tests F1 or F2.
- `test_with_nothing_planted_q_event_gains_nothing_beyond_its_noise` checks only that the mean is below 2 SE (one-sided),
  only on B0, and its docstring still reports the pooled, held-penalty numbers.
- All direction tests use the B0 base. None checks the headline on the full base B6, or the timing source (F3).
- `test_the_true_model_recovers_the_planted_kernel_for_most_cells`: its docstring still says "knots every 50 ms" (M15
  changed them to 25 ms), and it asserts coverage only for the kernel with nothing planted.
- There is no runner test that a simulated run never reads real counts in the fit stages. I checked this by reading
  instead: the cohort file stores only the drawn `DayRows`; the real counts are used only to choose the cells.

### F9. Minor and documented behavior worth noting
- `lfp_truth` and `nonlocal_truth` draw their responders from different streams (`_rng(..., "response", event_set,
  ...)` with `E_lfp` against `E_nonlocal`). Different cells respond in the two scenarios, so they are not paired mirrors.
  Compare them only through their own directions.
- Under M10, two `E_swr` events that share one ripple both sit at that ripple in `E_swr@lfp`. Under `lfp_truth`, that
  ripple's planted response is counted once, but the Q-lfp-start kernel reads it twice.
- `heldout_scores` catches only `UnitFitRefused`. Any other `ValueError` from a fold, for example the training day
  losing every row to the support rule, fails the whole day piece. The failure is loud, not silent.
- The launcher's default `--penalties` is `held`. The docs warn about it, and the tag keeps held and reml outputs in
  separate folders.

## Answers to the questions

**a. What a fold's fit takes from the full fit (default settings), and what happens on non-convergence.**
- It takes the choice, the search method and `finish`. Each cell's search starts at its full-fit log penalty for every
  REML block, matched by block name (`_parent_rows`).
- It does not take coefficients or the design. Centering, constraints, scales and the weighted kernels' means all come
  from the training rows (`_training_day`, `design_at`; tested).
- Two consequences:
  - A block the full fit left in the null space is never moved in the fold (F1, reproduced).
  - A cell whose interleaved iteration does not converge keeps its start, which is the full fit's penalties. It is
    scored with status `converged` and nothing in the scores marks it (F2, mechanism reproduced; 0/600 on synthetic
    days).

**b. A cell silent in one epoch: do the three linear predictors agree?**
- The checks (`expected_counts`) set the NaN baseline to 0 and leave that epoch's rows out of the cell's checks. This is
  correct.
- The held-out score refuses the epoch where the cell had no training spike (`SILENT_EPOCH`, tested) and is correct on
  the other epochs. Note that the fold's silence is judged on the fold's training rows, not the full day's.
- The mgcv script's `linear_predictor` is NaN on every row of the cell, and its `worst` hides the NaN (F4, reproduced).
- So the checks and the held-out score agree, and the mgcv script does not.

**c. Can a reader misread a left-out term as fitted?**
- Inside the comparison, no: `_why` compares term keys with `DayDesign.terms_left_out`, which is keyed by term keys.
- The records and the design table use design names under the same field name. A term with some pieces left out (one
  well) is `in_design: True` in the design table but "left out" for the comparison (F6).
- No code path I found produces a wrong gain from this. External readers of `records.jsonl` are at risk.

**d. How different are `lfp_truth` and `nonlocal_truth`, and is the right reason being tested?**
- They share the SWR events (`E_swr` with its ripple). They differ by `E_noswr`, which only the non-local truth has; by
  `E_lfp_only`, which only the LFP truth has; and by the timing of the shared events, the offset between event start and
  ripple start.
- A ±250 ms kernel absorbs any constant offset. Q-event against Q-lfp is therefore decided by the non-shared events,
  through dilution and missed events, plus per-event timing jitter. That is the right reason, and it is what M9's three
  sources split apart.
- On the synthetic days the offset is constant, so only the non-shared events can drive the result, and the timing
  source reads about 0 under both truths (F3).
- On real rows, the size of the difference depends on the real counts of `E_noswr` and `E_lfp_only` and on the real
  jitter. I had no real data and did not measure them; they should be measured on the first real day's cohort file.

## What I checked and found correct (by area)
- **Simulation:**
  - Only counts are drawn. The rows, events, kernel reach (`kernel_pairs`) and weight centering (`centered_weights`)
    are the model's own functions.
  - The lag sign convention is also checked independently by a brute-force test (`_brute`).
  - The forward draw:
    - order: a buffer of the last 75 rows, lag 1 first;
    - reset at each new piece, so no history crosses visits or gaps;
    - the carry across row blocks is correct and the padding is only at the end;
    - the hard refractory period blocks correctly;
    - the Poisson quantile is right.
  - Streams are keyed by seed, day, cell and purpose. "Nothing" plants exactly no response.
  - The truth's centering for clocks, the reward effect, `rew` and the wells matches the model's constraints.
  - The nuisance values are single defaults: one own-history shape for every cell, a 30 % share of responders. They are
    plausible but fixed.
- **Held-out comparison:**
  - The fold split is by whole visits within epochs.
  - Own history cannot cross a fold boundary (tested).
  - Training constants are applied to the held-out rows.
  - The score is the full Poisson log likelihood with the offset, on identical held-out rows for both models.
  - Gains are paired per session-fold with reasons. The sign is first model minus second; the per-spike and per-second
    scales are correct.
  - The gain refuses differing held-out row counts. A scored-row mismatch cannot arise here, because the scored rows
    depend only on the training epochs.
  - The cells-days-animals reduction goes through the shared summary.
- **Checks:**
  - Expected counts use the fitted linear predictor, the offset and the observed own history.
  - The randomized time-rescaling is exact for a Poisson count per row with a predictable intensity, and it is seeded
    per day and cell.
  - The dispersion and autocorrelation bands are stated as approximate.
  - All checks are in-sample and are labeled that way.
- **Plain responses:** the overlap test of matched windows (sorted, merged intervals) is correct; the counts and
  denominators are correct; a missing window is counted with its reason.
- **Run:**
  - `real` is refused without the flag at the plan and at every stage (`start_stage`), and on a dirty tree or another
    commit.
  - Source pieces must be `ok`, finished earlier and unchanged.
  - A stored fit is refused when its format or model terms differ from the code.
  - A simulated run's fit reads only drawn counts.
  - The held-out tag separates settings.

## What I did not look at
- The fitter (`analysis/regression/`), except to trace F1 and F2.
- `mpfc_rows.py`, the readings of `mpfc_series.py`, and `mpfc_series_statistics.py`.
- The slow tests.
- A null run on the full base B6, which I judged too slow for this review (E1 took 14 minutes for 3 days).
- The mgcv R side.
- Real data.
