# The mPFC series

The models of what a medial-prefrontal cell does around the hippocampal events: one Poisson model per cell
and recording day of the cell's spikes in each 2 ms row of the day's well visits. They are built in the rate
series' form ([rate_series.md](rate_series.md)): a base built in steps, one model for each question, and one
model with every term. The lead's decisions, the notation and the comparisons are in the plan,
`.claude/docs/plans/regression-convention/phase-8c-mpfc-series.md`; `mpfc_series.MODELS` is the table the
code runs. No model has been fitted to real spikes yet: the validation on simulated spikes comes first.

## The form

```r
gam(n_spikes ~ <terms> + offset(log(row length)), family = poisson)   # per cell and day
```

- The rows: the rate series' in-visit stop time of each epoch of the day at the decode's 2 ms bins, outside
  the reach of excluded time (`mpfc_rows.day_rows`). The outcome is a cell's spikes in a row; the offset is
  the log of the row's length, so a baseline is a log rate per second.
- One fit per cell and recording day, each epoch with its own baseline (`session`). The cells of a day
  share one design; the smoothness of every curve (the clocks, each kernel, the own history) is chosen by
  REML pooled over the day's cells, one log penalty per curve per day and model
  (`regression.responses.select_response_penalties`); each cell keeps its own coefficients. Held penalties
  (a fold, a rerun) fit every cell there (`responses.fit_responses`).
- The visit terms (`s(t_arr)`, `rew`, `s(t_arr, by = rew)`, `s(t_leave)`, `well`) are the rate series'
  terms on the shared definitions (`series_form`): the clocks on `log(t + 0.1 s)` over their bases, the
  weak penalty (a Normal prior of SD 2) on `rew` and on each well's level, one 0/1 column per well and no
  reference well. Each curve sums to zero over the day's rows.
- A kernel `s(lag, by = E_x)`: a row's term is the sum of a curve over the events of the set whose start is
  within 250 ms of the row's center, at the lag from the event's start. The curve is a cubic P-spline with
  knots every 50 ms over -250 to 250 ms, held at zero at both ends, with a second-difference penalty, one
  penalty block per kernel; with both ends held, every shape of a kernel is penalized. The curve at a lag
  is the log rate ratio of a row with one event of the set at that lag against a row with none within
  250 ms; two events add. `E_swr@lfp` places each `E_swr` event at its matched ripple's start.
- A weighted kernel `s(lag, by = E_x:m)`: the same with each event weighted by its `m` (`cur`, `len`,
  `rew`) less the mean of `m` over the day's events of the set with a value, so the unweighted kernel is
  the response at the mean `m` and the weighted one the change per unit of `m`. An event without a value
  of `m` leaves that weighted kernel only, and is counted.
- The own history `s(lag, by = own_spikes)` (B6): a row's term is the sum of a curve over the cell's spikes
  in the earlier rows of its piece within 150 ms (a piece is a run of rows of consecutive bins of one epoch
  and visit, so no history crosses a gap between rows), on `log(lag + 2 ms)`, 10 basis functions, held at
  zero at 150 ms with a second-difference penalty (the rate series' event-history form). Its columns are
  each cell's own, made for a chunk of cells when the fitter asks for them.
- The support rule reads the design, with the visits as the units (`support.MIN_UNITS`): an epoch with too
  few visits loses its rows in every model of the day; a term or kernel that fails is left out of the day's
  design and recorded. No cell is left out for few spikes. A cell with no spike in an epoch has no finite
  maximum (that epoch's baseline runs away) and its fit is not kept; a cell whose own-history columns are
  zero on every row is not fitted in a model with the own history. Both stay in every table with the
  reason.

The author's choices that change what a model is (each listed in the module docstring of
`mpfc_series`): the lag is measured to the row's center; an event's kernel reaches every row of its epoch
within 250 ms, rows of another visit among them; the weighted kernels are centered over the day, not per
epoch, and not divided by an SD; an `E_swr@lfp` event without a matched ripple start leaves that kernel.

## The table

Each model is its parent's terms and the terms in "Adds". Every question model and the joint model in this
table are on the full base B6.

| Model | Layer | Parent | Adds | Question |
| --- | --- | --- | --- | --- |
| B0 | base | - | `session` | How much does the cell fire in each epoch? |
| B1 | base | B0 | `s(t_arr)` | Does its firing change over a visit? |
| B2 | base | B1 | `rew` | Is it different after a reward? |
| B3 | base | B2 | `s(t_arr, by = rew)` | Does the reward effect change with time since arrival? |
| B4 | base | B3 | `s(t_leave)` | Does it change before leaving? |
| B5 | base | B4 | `well` | Does it differ between the wells? |
| B6 | base | B5 | `s(lag, by = own_spikes)` | Does it depend on the cell's own recent spikes? |
| Q-event | question | B6 | `s(lag, by = E_nonlocal)` | Does activity change around a non-local event? |
| Q-kinds | question | B6 | `s(lag, by = E_swr) + s(lag, by = E_noswr)` | Do the two kinds differ? |
| Q-lfp | question | B6 | `s(lag, by = E_lfp)` | The comparison: only the SWRs the LFP detects |
| Q-control | question | Q-lfp | `s(lag, by = E_noswr)` | The control: a No SWR event with every LFP SWR in the model |
| Q-lfp-only | question | Q-kinds | `s(lag, by = E_lfp_only)` | Does an SWR with no non-local event change activity? |
| Q-lfp-start | question | B6 | `s(lag, by = E_swr@lfp) + s(lag, by = E_noswr)` | Is the non-local event's start a better alignment than its ripple's start? |
| Q-content | question | Q-kinds | `s(lag, by = E_swr:cur) + s(lag, by = E_noswr:cur)` | Does the response depend on whether the event represents the current arm? |
| Q-length | question | Q-kinds | `s(lag, by = E_swr:len) + s(lag, by = E_noswr:len)` | Does it depend on the event's length? |
| Q-reward | question | Q-kinds | `s(lag, by = E_swr:rew) + s(lag, by = E_noswr:rew)` | Does it depend on reward on this visit? |
| joint | joint | Q-kinds | `s(lag, by = E_lfp_only) + s(lag, by = E_swr:cur) + s(lag, by = E_noswr:cur) + s(lag, by = E_swr:len) + s(lag, by = E_noswr:len) + s(lag, by = E_swr:rew) + s(lag, by = E_noswr:rew)` | What is each with every other term in the model? |

The variants that are fitted beside the table (`mpfc_series.VARIANTS`, made by `on_base`): every question
model and the joint model on the session base, named `<model> on B0` (B0's terms and the terms the model adds
to B6), and `Q-kinds on B5` (the visit terms without the own history).

## The code

| Part | Where |
| --- | --- |
| The rows, the cells and the event sets of a day | `analysis/replay_models/mpfc/mpfc_rows.py` |
| The model table, the design of a day and model, the fit over the day's cells, the readings of one fit | `analysis/replay_models/mpfc/mpfc_series.py` |
| Many responses on one design, REML pooled over them | `analysis/regression/responses.py` |
| What the families share | `analysis/replay_models/series_form.py`, `series_readings.py` |

The readings of one fit, per cell (`mpfc_series`): `kernel_curves` (each kernel on a 10 ms grid from -240 to
240 ms), `kernel_difference_curves` (SWR less No SWR, its band from the joint covariance),
`own_history_curves`, `clock_curves` (the arrival and leaving curves and the reward effect), each with the
estimate, its standard error, the pointwise band and the simultaneous band (`regression.bands`); and
`simple_values` (`rew`, each well's level less the mean of the day's wells with a level). A value that
cannot exist has `why_no_value`, with a reason of `series_form.NO_VALUE_REASONS`.

The same models by mgcv, on one synthetic day (`scripts/checks/compare_mpfc_series_to_mgcv.py` and `.R`;
the fixture is compared by `tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py`): a kernel is
`s(L, by = W, bs = "ps", k = 13, m = c(2, 2), pc = list(L = c(-0.25, 0.25)))` (both ends held by the two point
constraints), the own history `s(Lo, by = Wo, bs = "ps", k = 10, m = c(2, 2), pc = log(0.150 + c))`, the
reward-effect curve `s(la, by = rew)` with `pc`'s general linear constraint (its mean over the rows with `rew`
1 is zero), `rew` and the wells by `paraPen`. At the same penalties the curves, standard errors, linear
predictor, deviance, edf and REML score agree to rounding; each cell's REML choice alone agrees to the
searches' tolerance; mgcv's fit of the cells stacked, each with its own copy of every term and the copies'
smoothing parameters tied by `id`, makes the same pooled choice with the same curves and bands; and mgcv's
REML scores summed over the cells are smallest at the pooled choice.

## Not built yet

The run stages (plan, cohort, fit, read, summarize), the simulated spikes and the validation, the held-out
comparison on blocks of visits, the reductions over cells, days and animals, the goodness of fit, the
model-free peri-event quantities and the theta-phase modulation.
