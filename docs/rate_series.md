# The visit rate series: its models

This page mirrors the table of models of the rate series,
`visit_rate.MODELS` in `src/continuum_swr_replay/analysis/replay_models/rate/visit_rate.py`, which is the
one source. `tests/repository/test_rate_series_mirrors_the_table.py` fails when this table and the code
differ. The decisions behind the series are in
[design/2026-11-20-regression-convention-and-figure04.md](design/2026-11-20-regression-convention-and-figure04.md),
thirty-second round.

## The form

Every model is a Poisson model of the event starts of one kind (SWR or No SWR) in the in-visit at-risk
bins, with the offset `log(exposure)`, fitted once for each unit of the fit (a recording day or an
animal), each session with its own intercept (`session`). In mgcv notation:

```r
gam(n_start ~ <terms> + offset(log(exposure)), family = poisson)
```

- `t_arr`: the time since the first poke-in; `t_leave`: the time until the final poke-out. Both curves
  are on the log axis `log(t + 0.1 s)`, knots even on that axis. Curves and counts are given in seconds at
  points even on the same axis (dense in the first second; no point at 0, where no bin is); each point's
  count cell is the window around it on the axis.
- `rew`: 1 from the pump onset of this visit on, 0 before it and 0 on a visit with no reward.
- `s(t_arr, by = rew)`: the reward-effect curve, zero where `rew` is 0 and summing to zero over the
  unit's bins where `rew` is 1 (each bin once, not weighted by its at-risk seconds), so that the
  coefficient of `rew` is the mean reward effect over those bins. `rew` 0 holds two states: a rewarded
  visit before its pump onset, and a visit with no reward. The records and each point of the reward
  effect carry the visits and at-risk seconds of the three states. Where no visit with no reward has
  data, the effect compares the rows after the pump only with those before it; where neither has data
  the penalty sets the curve.
- `R_past`: the outcomes of the ten visits before (lag 1 is the visit before), each +1/2 a reward, -1/2
  an omission and 0 where the session has no such visit, so that no bin is dropped and every model runs
  on the same rows. This is the author's way of carrying out the lead's decision "Keep" (an earlier
  outcome that does not exist counts as neutral); on a bin with all ten known it is the 0/1 coding less
  1/2, a constant the session's intercept takes.
- `trial`: the visit's place among the session's port experiences.

An animal's fit chooses each curve's stiffness by REML; a day's (or a session's) fit holds the stiffness
its animal's fit chose (lead, 2026-11-29, 14:47: "Animal stiffness"), and keeps its own coefficients. The
coefficient of `rew` (and of every simple term that is read) has the weak penalty, a Normal prior of mean
0 and SD 2. The bands of a unit are conditional on the chosen stiffness (no correction for its choice),
and the band across units resamples the units' point estimates; a correction is not implemented.

## The table

Each model is its parent's terms and the terms in "Adds". A model is "Built" when every one of its
terms is; the builder refuses the others and names what each missing term needs.

| Model | Layer | Parent | Adds | Built | Question |
| --- | --- | --- | --- | --- | --- |
| B0 | base | - | `session` | yes | How common is each kind? |
| B1 | base | B0 | `s(t_arr)` | yes | Does the rate change over the visit? |
| B2 | base | B1 | `rew` | yes | Is the rate different after a reward? |
| B3 | base | B2 | `s(t_arr, by = rew)` | yes | Does the reward effect change with time since arrival? |
| B4 | base | B3 | `s(t_leave)` | yes | Does the rate change before leaving, beyond what the event rule gives? |
| B5 | base | B4 | `s(lag, by = H_self)` | no | Do events of a kind come in clusters? |
| B6 | base | B5 | `s(lag, by = H_other)` | no | Does one kind follow the other? |
| Q-history | question | B6 | `s(log(lag), by = R_past)` | no | Does reward history beyond this visit's outcome matter? |
| Q-value | question | B6 | `value` | no | Are events more or less frequent at a well the animal expects to pay? |
| Q-surprise | question | B6 | `value + rew:value` | no | Does a reward change the rate more when it was not expected? |
| Q-drift | question | B6 | `s(trial)` | no | Does the rate change slowly over the session? |
| Q-uncertainty | question | B6 | `uncert` | no | Are events more frequent when the animal is unsure about this well? |
| Q-uncertainty-drift | question | Q-drift | `uncert` | no | Are events more frequent when the animal is unsure about this well, with the drift over the session in the model? |
| Q-rule-change | question | B6 | `s(since_rule_change)` | no | Does the rate change after the reward rule changes? |
| Q-patch-switch | question | B6 | `s(since_patch_switch)` | no | Does the rate differ just after the animal moves to a new patch? |
| joint | joint | B6 | `s(log(lag), by = R_past) + value + rew:value + s(trial) + uncert + s(since_rule_change) + s(since_patch_switch)` | no | What is each question's effect with every other question's term in the model? |

The three layers: the base (B0 to B6, a chain), one model for each question (the base and that
question's term), and the joint model (the base and every question's term). The base model is B6.
