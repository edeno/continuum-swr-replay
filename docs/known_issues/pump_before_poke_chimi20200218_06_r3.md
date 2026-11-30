# A pump pulse before the poke: chimi 2020-02-18, epoch 06_r3

**Status:** open; kept as recorded. Measured 2026-11-30.

## What is seen

In chimi's epoch `06_r3` of 2020-02-18, the hardware record has a pulse on the
reward pump of well 5 (`Pump6`) 3.475 s **before** the first poke-in of the
visit to that well. The pulse lasts 0.8 ms. No poke at well 5 is in progress
at that time, so the pulse is in no visit.

The loader credits a pump to a visit only when the pump onset is inside the
visit, from its first poke-in to its final poke-out
(`data_loaders/trials.py`, `make_physical_poke_intervals` and
`_collapse_physical_pokes_to_port_experiences`). This pulse is outside every
visit, so it is an orphan pump (the port experiences' `attrs`
`unmatched_pump_events`; the loader logs a warning), and the visit after it is
an omission (`is_reward` False).

In the shared behavioral-context cache of 2026-10 this visit is visit 25 of
the epoch (`well_visit_id` 25).

## Disagreement with the behavioral model

The behavioral model's trial table (`alison_behav.TrialsInfoByEpoch`) counts
this visit as rewarded. Of chimi's visits, it is the one where the two
rewards disagree after the 2026-11-30 change that reads the hardware events
over the lab's whole interval (`docs/development.md`, data flow, step 4); the
other disagreements were first visits of an epoch, and that change removes
them. After the change the visit is visit 28 of the epoch, because three
whole visits before the first position sample are now read.

## Why it is kept

A 0.8 ms pulse 3.5 s before the poke cannot deliver a reward at the poke. The
rule that a reward is a pump onset inside the visit is the task parser's rule,
and one exception for one visit would be a second rule. The visit stays an
omission in the tables; the disagreement with the model is known and is this
one visit.

## How to check it

Read the hardware events around the visit with
`data_loaders.events.load_dios("chimi20200218_.nwb", (t - 40, t + 10))`, where
`t` is the visit's `first_poke_in_time` in the session cache. This only reads
the database.
