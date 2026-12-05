# Phase 8 handoff: what a new session needs to start the mPFC models

Written 2026-12-02 for the session that takes the mPFC work (the lead: "I'm probably going to start another
session and agent to handle the mpfc code. I imagine it will have to branch off the work here."). Read this
first, then [phase-8-mpfc.md](phase-8-mpfc.md) (the plan as written on 2026-11-23, before the rate and content
series existed in their present form; this file says where it is out of date).

## 1. Where to start

- Branch from the tip of `content-series` (it holds the rate series, the content series and everything they
  share), in a new worktree and on a new branch (for example `git worktree add -b mpfc-series
  /cumulus/edeno/continuum-swr-replay-mpfc-series content-series`, then link `Processed-Data` to the main
  checkout's; never commit the link). Nothing of this work is in master yet. Never merge into master without
  the lead's explicit yes.
- `content-series` keeps moving (the real content runs, Figure 5). Merge it into the mPFC branch often.
- Before changing shared code (`analysis/regression/`, `analysis/replay_models/series_form.py`,
  `series_readings.py`, `series_comparison.py`, `visit_covariates.py`, `visit_design.py`, and the runner
  `scripts/replay_models/rate/_rate_series_run.py`, `launch_rate_series.py`), tell the session that owns the
  rate and content series (its name for messages is `continuum-swr-regression`). Rate and content runs read
  these files; the rate series has pinned tests that must pass unchanged
  (`tests/analysis/replay_models/rate/test_base_steps_pinned.py`, `test_visit_rate_statistics.py`,
  `test_rate_series_comparison_unchanged.py`).
- Do not touch the frozen run worktrees (`-content-realrun1/2/3`, `-content-valrun2`, `-rate-realrun5`), their
  run folders under `Processed-Data/replay_content/models_*_series/`, or their tmux sessions (`content_*`,
  `csr_*`, `rate_*`). The other figure sessions' worktrees are not ours either.

## 2. What exists for mPFC

- The current analysis, in the older design: `src/continuum_swr_replay/analysis/pfc/` (the batched ridge GLM,
  the held-out blocks, the control-draw null, the marked kernels, the stop context), `scripts/pfc/`, Figure 6
  (`scripts/figures/generate_figure06.py`; the mPFC figure was Figure 5 until 2026-12-01), the summary
  `paper/reported/mpfc.json` (604 values, all pending), and the design notes
  `docs/design/pfc_unit_glm_estimator.md`, `pfc_marked_event_kernels.md`, `pfc_marked_model_family.md`.
- The plan: [phase-8-mpfc.md](phase-8-mpfc.md) and open question e of [overview.md](overview.md) (a penalty
  chosen over the units of one session, or the declared-penalty rule).
- An unmerged first part: branch `mpfc-convention` (worktree `/cumulus/edeno/continuum-swr-replay-mpfc-model`,
  six commits of 2026-11-23, 2,265 lines): the fit bins and events on the well-visit subset, trial folds with
  a training margin of the kernel's half-width, the shared design of a session's unit models, planted
  scenarios, population numbers reduced session to day to animal, canonical events that carry the well-visit
  label. Its base is 2026-11-23: port it onto the present shared code, do not merge it blind.
- Older unmerged work: branch `feature/pfc-marked-event-kernels` (2026-10-02).

## 3. The pattern to follow

The rate and content families have one form; the mPFC models should be the third family in it.

| Piece | Rate | Content |
| --- | --- | --- |
| Model table as data (base in steps, a model per question, a model with every term) | `rate/visit_rate.py` (`MODELS`) | `content/content_series.py` (`MODELS`) |
| Readings (values, curves with simultaneous bands, over animals, spread over days) | `rate/visit_rate_statistics.py` | `content/content_series_statistics.py` |
| Simulated response on the real rows, scenarios, a truth for every reading | `rate/simulated_response.py` | `content/content_series_simulation.py`, `content_series_noise.py` |
| Goodness of fit | `rate/series_checks.py`, `model_checks.py` | `content/content_series_checks.py` |
| Held-out comparison (one harness, a family part) | `rate/rate_series_comparison.py` | `content/content_series_comparison.py` |
| Run stages (plan, cohort, fit, read, summarize, heldout, checks) | `scripts/replay_models/rate/*.py` | `scripts/replay_models/content/*.py` |
| Reported values | `reported/behavior/rate.py` | not built yet |

Shared: the fitter (`analysis/regression/`: likelihoods, penalized Newton, REML, P-splines, terms, support,
the loop over the units of the fit), `replay_models/series_form.py`, `series_readings.py`,
`series_comparison.py` (`HeldoutFamily`), and the runner's family registry (`FAMILIES` in
`_rate_series_run.py`). Docs: `docs/rate_series.md`, `docs/content_series.md`,
`docs/design/regression_fitter.md`, `docs/development.md`. Plans with the lead's decisions:
[phase-5c-rate-series.md](phase-5c-rate-series.md), [phase-6c-content-series.md](phase-6c-content-series.md).

## 4. The working rules (the lead's; they hold for the mPFC work too)

- A choice that changes what a model is, what a reported number means, or what counts as evidence goes to
  the lead first, one at a time, in plain words with a recommendation. How a figure is drawn, code structure,
  tests and docs are the session's.
- A simulation validation comes before a real fit is read, and the lead sees it first. Simulations use the
  real regression code; only the outcome is drawn.
- A real run is launched from a frozen worktree at one clean commit (the runner refuses a dirty tree and
  another commit than the plan's).
- Failing test first for a defect. Independent review at phase boundaries. A worker's conclusion (a cause, a
  finding) is verified before it is reported.
- A result number in a reply or a doc is read from `paper/reported/<summary>.json`; a draft-run or diagnostic
  number is labeled as such.
- Consistency across the model families: a rule for one family's form goes to the others, in shared code; a
  difference needs evidence shown to the lead.
- No exclusion until the end (keep every value with its counts); describe an effect with a curve and its
  variability, not with a declared time window.
- The lab's Spyglass database is read-only. Never `uv run` in a side worktree (use the main checkout's
  environment with `PYTHONPATH=src`); `JAX_PLATFORMS=cpu` for commands that need no GPU; stage files path by
  path; American spelling; workers stop only processes they started.
- The lead does not want added estimation machinery without a good reason (2026-12-02: no clustered standard
  errors, no smoothness-uncertainty bands, no split-sample correction, no rewrite of per-day levels).

## 5. Lessons of the rate and content work that bear on mPFC

- Few seeds mislead: per-animal biases read from five simulated data sets were wrong twice; use ten or more
  data sets, or a fast independent fit with tens of seeds.
- A curve's band is too narrow when REML puts the penalty at its limit (the fit is then a straight line on
  its axis); a flat curve with a tight band is not evidence of no shape. Evidence for a term then comes from
  the held-out comparison, read with every other term in the model (a term tested alone can show a small
  false gain when it resembles a term that is there).
- A reference level must have data (a session whose reference arm had no content lost every event); a weak
  pull toward zero on per-day levels moves the shared terms.
- Events of one visit are not independent (SWR events avoid the arm of the events before them, No SWR events
  repeat it), and event length shapes content strongly. For peri-event kernels this matters: responses to
  events in a burst overlap.
- The rate and content models analyze the same events: non-local events that start inside a well visit while
  the animal is still, with at-risk time before the start (`visit_design.visit_timebins`,
  `content_series.leave_out_not_at_risk`).

## 6. To settle with the lead before modeling

1. **The event sets.** Figure 6 today takes "SWR" as every detected SWR and "No SWR" as every non-local event
   that overlaps none; the rate and content series take both kinds as non-local events split by SWR overlap.
   Reconcile or state the difference. The treatment of long stays (a limit at 20 s after arrival, clocks to
   the full time, or leaving long waits out) is open and will be decided once for rate and content; it
   changes the event sets.
2. **The unit of the fit and the penalty rule** (open question e): a model per unit with a shared design per
   session; whether smoothness is chosen over a session's units; what "per animal and per day" means for
   units.
3. **The questions.** The plan's: does a No SWR event change mPFC activity against matched windows, and how
   does that compare with SWR events. Candidates the content series now makes possible: does the response
   depend on what the event represents (current against remote arm; the arm's uncertainty or value), on
   event length, on the event's place in a burst.
4. **What is kept of the older design** (the matched-control draws, the per-unit test, the marked kernels)
   and what is retired; uncited is not unneeded: an analysis nothing cites is a question for the lead.

## 7. Practical cautions

- Cohort: the epoch register analyzes 238 epochs since the first-exposure sessions came out; the mPFC inputs
  and summary were made for 242. Only some sessions have mPFC units.
- A rebuild of the event tables is pending the lead's go (two noise rules, chimi 2020-02-23 tetrodes, the
  8-sample minimum, the Carey theta gate, the loader fix); every mPFC result is rerun after it.
- GPUs: zephyr cards 2 to 9 (cards 0 and 1 hold another user's jobs) and breeze's ten. The rate and content
  runs have priority by the lead's decision (2026-12-02); check `nvidia-smi` before each job and coordinate.
- The mPFC family is the one case with many outcomes on one design (the units of a session): the plan's
  entry point batches the units; check memory per card before a full run.
