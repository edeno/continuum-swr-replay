# Correctness review: many-responses fitter, interleaved search, per-response choice

2026-12-02. Branch `mpfc-review-fitter` at `d2f1db1c4`. Code reviewed:
`src/continuum_swr_replay/analysis/regression/responses.py`, `interleaved.py`,
`per_response.py`, and their tests (`tests/analysis/regression/test_responses.py`,
`test_interleaved.py`, `test_per_response.py`), read against `newton.py`, `reml.py`,
`docs/design/regression_fitter.md` and mgcv's source (`bgam.fitd`, `Sl.fitChol`,
`initial.sp`, `initial.spg`).

Scope: defects that would make a number wrong, a failure silent, or a result depend on
something it should not. Not style. Experiments: CPU, float64, synthetic data only; the
scripts are in `.claude/research/2026-12-02-mpfc-review/` (not committed). The three test
files pass (84 tests, 123 s, 8 CPUs).

## Findings, most severe first

### 1. Hang (or a start at the upper bound) in mgcv's starting values when a block is held

Severity: silent failure / hang. `responses.py:1804-1820` (`_initial_from_diagonal`),
used by the default path through `per_response._initial_each` (`per_response.py:362-368`,
called at `per_response.py:819` and, for any NaN entry of a per-response start, at
`per_response.py:825`) and by the pooled `start="initial"`.

The held blocks' columns enter the mean share `xx / (xx + s)` with a fixed `s`, and only
the free blocks' `s` scales. mgcv's `initial.sp` has no held blocks; its loops end because
every column's share falls with the scale. Here the share is bounded on both sides by the
held columns:

- held blocks with large penalties that dominate the penalized columns: the share cannot
  reach 0.4 from below. The second loop divides `scale` by 10 until it underflows to 0 and
  then loops forever.
- held blocks with weak penalties that dominate: the share cannot fall to 0.4. The first loop
  multiplies `scale` up to `inf`. Then `inf * 0` on a held column gives NaN, `nan > 0.4` is
  False, and the loop exits. Every free block starts at the upper bound, 20.

REPRODUCED (`exp1_initial_hang.py`, `exp1b_share_bounds.py`): `_day(3)` (two smooths, own
block of 4) with blocks 0 and 1 held at 20. The share's range over the free scale is 8.5e-9
to 0.222, so it never reaches 0.4. `_initial_from_diagonal` did not return in 120 s, and the
full `select_response_penalties(choice="per_response", search="interleaved", finish=False,
held=...)` did not return either (killed by `timeout`). With blocks 0 and 1 held at -5, the
share stays in 0.776 to 0.998, and the call returns `[-5, -5, 20]` in 8 ms with a NumPy
"invalid value" warning.

When it is reached: `fit_day` holds a block whenever `held_log_penalties` names it
(`mpfc_series.py:2073-2078`), for example the base's curves held at earlier values while a
new kernel is chosen. The weak slopes of the current series (1 to 7 one-column blocks
beside a 42-column curve) stay inside the safe range. No test runs the initial start with a
held block (`test_the_initial_start_is_where_the_mean_share_crosses_its_target` passes
`{}`; `test_a_start_per_response_and_a_held_block` gives a start with no NaN, so the start
is never computed).

How to settle it: bound both loops (mgcv's own loops end only because the share is
monotone and spans 0 to 1), or compute the target share over the free blocks' columns only.
Add a test that holds a large block at 20 and at -5.

### 2. The default path returns a fit at mgcv's starting values when a response's iteration does not converge, with nothing in the fit itself to show it

Severity: silent failure (at the interface). `per_response.py:838-859` and `:892`.

For a response whose interleaved iteration stops without converging (iteration limit, no
progress, failed), `finish=False` sets that response's `rho0` back to its reference (mgcv's
start) and its start to zero (`:839-840`). It then fits it there by Newton, scores it, and
returns it with status `CONVERGED`, a finite score, a finite covariance and finite edf. Only
`PerResponseFit.converged[b]` (False) and `reason[b]` say otherwise. The pooled path raises
`PenaltySearchNotConverged` in the same situation (`interleaved.py:468-473`), and the docs
(`regression_fitter.md:1149-1155`) do not say what `finish=False` does for such a response.
`fit_day` copies the fit's beta, covariance and edf as usual (`mpfc_series.py:2242-2251`
reads only `fit.converged`, the Newton status). The search's `converged` goes to
`DayFit.search`, where `fit_mpfc_series.py:440` only counts it.

REPRODUCED (`exp3_not_converged.py`): `_day(5)` with `InterleavedControl(max_iterations=9)`
stops response 3 at "iteration limit". It comes back with `rho = [1.48, 1.46, 5.84]` (its
reference) against `[-0.05, 10.16, 3.17]` when it converges, edf off by
`[-0.91, +2.23, -1.30]`, status `converged`, score and covariance finite,
`converged = False`. The pooled call with the same control raises.

Note: a "no progress" stop (ten iterations without a new smallest change) on a weakly
identified cell would take this path in real use. No such stop was seen in the synthetic
cases. No test covers `finish=False` with a response that does not converge:
`test_the_iteration_record_per_response` uses the default `finish=True`.

How to settle it: decide what a non-converged response should return under `finish=False`
(raise, NaN, or the iteration's last log penalties), and make the status or the coefficients
carry it. At minimum, document it and make `fit_day` treat it like a fit that failed.

### 3. The answer alone is much further from the exact optimum on low-count responses than the docs report

Severity: wrong result (an accuracy claim that does not hold where it matters).
`regression_fitter.md:1061-1066` says the working-model fixed point is within about 0.01 to
0.07 of the Laplace optimum in a log penalty, and every reading not in a null space is
within 0.034 of its standard error. Every case in that table is well sampled.

REPRODUCED (`exp4_sparse_cells.py`): `_day(5, n_rows=3000, n_responses=8)`, with cells
replaced by 1, 2, 3, 5, 8, 15 and 40 random spikes (plus one cell of 1,436 spikes). The
per-response answer alone is compared with the same call with the finish. On the smooth
with a real effect (block 0), the difference in that block's part of the linear predictor,
in units of the exact fit's standard error (largest over 300 rows), is:

| spikes | 1 | 2 | 3 | 5 | 8 | 15 | 40 | 1436 |
|---|---|---|---|---|---|---|---|---|
| reading / SE | 0.70 | 0.56 | 0.77 | 0.16 | 0.14 | 0.009 | 0.13 | 0.001 |

The log penalties of that block differ by 0.26 (40 spikes: 2.41 against 2.15) and 0.32
(5 spikes). Every response reports `converged`. In the mPFC fits, the kernels are informed
only by the spikes near rare events, and the own history by a cell's own spikes, so many
blocks are in this regime even when the cell fires thousands of times.

Related, not a code defect: the per-response choice is a local search from mgcv's start
with no grid. On a 3-spike cell, the nested choice and `reml.refine_penalties` from the same
start both stop at score 19.108 (`[20, 20, 20]`), where `select_penalties` from its grid finds
19.013 (`[-0.63, 14.7, 16.0]`). The interleaved answer with the finish lands in the other basin
(`exp5_sparse_vs_reml.py`, `exp6_jump_basin.py`). The flat-block jump did not cause this:
the walk ends in the same place. So "each response's choice equals `select_penalties` on it
alone" holds only where the score has one optimum.

How to settle it: add low-count cells (and a kernel with few events in reach) to the
accuracy table, and state the limit in terms of counts. Decide whether the default needs
the finish for such blocks, or a check that flags them.

### 4. `converged` in the answer alone comes from the iteration only, not from the final fit

Severity: fragile. `per_response.py:851` and `:892`. Under `finish=False`, `converged[b]` is
the iteration's convergence. The Newton refit at the iteration's log penalties
(`per_response.py:849`) can end otherwise (step limit, no finite maximum at a log penalty
near the lower bound). Its status then shows that and its score is NaN, while `converged`
stays True. Read only, not reproduced. `fit_day` sets beta to NaN for such a fit, so the
coefficients are safe there, but `DayFit.search.converged` overstates.

How to settle it: `converged &= fit converged` in the answer alone.

### 5. The device memory bound leaves out two allocations of the default path

Severity: fragile. `responses.py:1041-1054` (`working_bytes`, the basis of the automatic
chunk at `:1010-1015`).

- `_weighted_diagonals` (`responses.py:1721`) puts `X_given**2`, a second `n x p` array, on
  the device. The default path calls it once per call for the start values, while the
  responses' kept parts are being filled toward `KeptChunks.device_bytes`. At 2,400,000 rows
  and `p = 325` that is 6.2 GB beside the bound, the full kept share and the chunk.
- `_interleaved_each` holds `H` for every response in the choice, `(k, P, P)`
  (`per_response.py:696`), and runs `_working_each` over all `k` at once, with no chunking
  (`:762`). Its vmapped body makes about six `(k, P, P)` temporaries (A, its factor, the
  inverse, its transpose, `C * C`, `C * H`), and `H.at[c].set` copies `H`. At `k = 510`,
  `P = 334`, each array is 0.46 GB, so about 3 to 4 GB.

Together, at the largest day, these are about 10 GB outside the formula against a margin of
`KEEP_DEVICE_MARGIN` x 80 GB = 8 GB. Today the auto chunk is the power of two below what fits,
which usually leaves slack. On a 40 GB card (margin 4 GB) the start values alone exceed the
margin. Separately, `device_limit()` reads `bytes_limit` of `jax.devices()[0]`, which on a card
shared with another process (allowed with preallocation off) is not the free memory. Read and
computed only, not run on a GPU.

How to settle it: add `n p` (start values) and `c_small k P^2` (the all-response small
matrices) to the formula or chunk them, and measure the default path's peak on one GPU day.

### 6. mgcv's start uses the intercept-only weights, not mgcv's `mustart`

Severity: fragile (a stated equivalence that is not exact). `responses.py:1740-1751` and
the docstring at `:1755-1769` ("as `initial.spg` calls it"). mgcv's `initial.spg` and
`bgam.fitd` (iteration 1) weight the design at `mustart` from `family$initialize` (Poisson
`y + 0.1` per row, Bernoulli `(y + 0.5) / 2`), not at the intercept-only mean. Only the start
differs, so the fixed point is the same where it is unique. But a flat block stops at a
start-dependent value (documented), and finding 3 shows two basins on a sparse cell, so the
answer can depend on it. Read against the R source, not reproduced.

## Test gaps (behaviors with no test that would fail if they broke)

1. The default path itself (`choice="per_response"`, `search="interleaved"`,
   `finish=False`) on more than one response: no test compares its answers with anything.
   `test_the_interleaved_answer_alone_runs_no_reml_derivatives` checks only `converged`,
   NaN gradient and finite score and covariance. The comparison with `bam` is for one
   response with no own block, no inactive part and the Poisson. I checked it myself
   (`exp2_default_independence.py`): whole, chunks of 2, each response alone, and the pooled
   interleaved answer of each response alone agree within 2e-13 in the log penalties and
   4e-13 of the largest coefficient, with an own block and with inactive rows and columns.
2. `test_chunks_and_the_other_responses_change_nothing` and
   `test_each_response_is_select_penalties_on_it_alone` run the interleaved search only with
   `finish=True`, so the default's chunk independence is not under test.
3. `finish=False` with a response that does not converge (finding 2): no test.
4. Held blocks with the initial start (finding 1): no test.
5. The Bernoulli through the interleaved and per-response searches: no test (only
   `fit_responses` is tested with it). Checked (`exp7_bernoulli.py`): nested and finished
   interleaved per-response choices equal `select_penalties` per response (coefficients
   within 1.1e-7 of the largest; on the one response with no block in its null space, log
   penalties within 5.2e-8). The answer
   alone is within 0.03 in a non-null log penalty and 0.17 of the SE in the coefficients.
6. `converged` against the final fit's status under `finish=False` (finding 4): no test.
7. The memory bound: `test_without_a_response_chunk_the_largest_that_fits_the_device_is_taken`
   and `test_the_device_budget_is_checked_before_the_first_allocation` test the arithmetic
   against a monkeypatched limit, not a measured peak, and not the start values or the
   small-matrix kernel (finding 5).
8. Low-count responses (finding 3): the "low count" response of `_different_day` has about
   20 spikes and is compared only with the finish or the nested search.

The tests that exist assert what their names say. Their tolerances (1e-6 off the null
space against the exact search, 1e-9 to 1e-12 for rounding equalities) are tight enough to
catch a leak between responses.

## Verified correct (by reading, and where marked by experiment)

- Independence of responses on the default path: every per-response quantity is computed
  under `vmap` or with masks over `running` and `trying`. Filled copies (copies of the
  chunk's first response, `filled` built the same way in `chunk_of`, `_interleaved_each`,
  `_Chunk.inactive_parts` and `fit`) are sliced off before use. No `any` or `all` over
  responses steers a response's step. The global iteration counter is shared, but every
  response starts at iteration 1. Results are scattered back by position into `kept` and
  then into response order. Experiment 2 above.
- Padded rows: weight 0 in every likelihood, information, score, saturated likelihood,
  intercept weight and design check. The REML score has no `n` or dispersion. Padding
  changes no edf or count.
- `Inactive`: columns zeroed in the design, the identity in `A` (log 1 = 0 in `log|A|`,
  zero in `A - S` for the edf), excluded from `M_p` (`_n_null`), NaN in coefficients, `A`
  and covariance, zero in starts. The same in the fixed fit, the nested evaluation
  (`_derivatives`), the working model (`_working_one`), the pooled answer alone
  (`_State.result`) and the per-response final scores. Experiment 2 with inactive rows and
  columns.
- The working-model REML gradient and Hessian (`interleaved._working_one`): derived by hand.
  They match `Sl.fitChol` up to the dispersion 1 and the diagonal penalties in the
  eigenbasis (the derivative of `-f'b` is `b'S_j b`, the trace terms as coded, symmetrized).
- The step (`_step_one`) against `Sl.fitChol`: unconverged directions `|g| > tol` or
  `|H_jj| > tol`, absolute eigenvalues floored at `sqrt(eps)` of the largest, capped at 4.
  The step halving against `bgam.fitd`: `grad . step > 1e-7 dev` at the trial. The
  coefficient halving: up to 30, penalized objective at the new penalties (here a step no
  halving accepts is not taken; mgcv takes the 30th halving, a negligible difference).
  Convergence: relative change of the penalized deviance after iteration 2. `crit` and
  `tol` as `bgam.fitd`.
- The exact per-response control (`_control_one`): acceptance, halving, last step, probes,
  jump and park are per response under `vmap`. `MAX_ROUNDS` counts rounds that equal the
  evaluations of every response still active, so it does not couple responses. Warm starts
  are updated per response.
- Float64: every kernel is a `float64_kernel` or runs inside `in_float64`. A Cholesky failure
  gives NaN, caught by `_factored` and turned into a status or a stop, never a silent jitter.
  The `exp` overflow in a diverging coefficient step fails the halving test and the step is
  not taken.
- The pooled answer alone labels the iteration's coefficients `CONVERGED` without a Newton
  fit. At the default `epsilon` they are within 4e-11 SE of the Newton fit at the same log
  penalties (`exp8_pooled_alone_not_refit.py`).
- Kept parts: device and host accounting in `parts` and `drop` is consistent. A part is
  dropped only for a response whose search has ended. The set-aside responses' parts are not
  dropped before their final fit.

## Not looked at

- `_derivatives` (the exact Laplace derivatives with own blocks and per-response stacks)
  beyond reading it. I relied on the existing tests against `reml`.
- The pooled nested search and the grid (`_grid_start`, `grid_subset`) beyond their use of
  `_ResponseEvaluator`.
- Any GPU behavior, compilation counts and timings; `fit_day` beyond how it consumes
  `PerResponseFit`; the mPFC mgcv fixture (`test_mpfc_mgcv.py`); `compare_interleaved_to_bam.R`
  beyond the variants.
