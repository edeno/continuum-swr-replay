# Analysis exclusions: what was studied and not adopted (2026-12-07)

## The reference-electrode noise rule (REF)

A second noise rule was built beside N2 on the branch `noise-rules-stage1`
(`noise_rules.reference_noise_blocks`, `reference_day_median`, the `REF_*`
constants, and `features.spike_band_window_level`): per 1-s window, a reference
electrode's 600 to 6000 Hz robust SD over its median of the day; a core of 5 or
more windows at 2 times or more, extended while at 1.5 times or more, masked for
every tetrode on that reference (decision records D47, D48).

The lead did not adopt it (2026-12-07: "REF: not needed; N2 only"). On the 238
analyzed epochs its one block (electrode 17 of senor 2020-11-02 10_r5) lies
inside an N2 block, and its threshold sits on a continuum of window levels, not
at a break. Its code, its tests and its raw-trace reader were removed on the
branch `rebuild-masks`; they are in the history of `noise-rules-stage1`.

## Exclusions as hard drops

The first design (the lead, 2026-12-07 morning) put the new intervals into
excluded time, so that they dropped events and seconds as the artifact mask
does. The lead replaced it the same day: the rules label rows and time, the
tables keep every row, and one selection setting says which reasons apply
(`event_definition/analysis_exclusions.py`). The artifact mask stays the only
hard drop. The epoch tails (before the first poke-in, after the last poke-out)
are stored and labeled but not applied this round.
