# The block count continues an old count when a contingency label repeats

*Open* (measured 2026-11-29 on the `qvals_table` of that date; not fixed).

`qvals_table`'s `trials_since_block_change` is a count of the trials within each epoch and contingency
label (`analysis/behavior/covariates/qvals_table.py`, `_add_nominal_contingency`: a `cumcount` grouped by
`contingency_count`). When a label is used again later in the same epoch, after another block, the count
of the later block continues the count of the earlier one in place of starting at 0. In chimi 20200213
04_r2 the programmed reward probabilities change at trial 171 and the count does not restart there; one
analyzed visit has the wrong count. In the same check the count's restarts and the changes of the
programmed probabilities disagree in three of 242 sessions (chimi 20200213 04_r2, peanut 20201127 14_r7,
peanut 20201202 02_r1); only the first is explained. The rate series reads the column as it is
(`analysis/replay_models/visit_covariates.py`, `SINCE_RULE_CHANGE`); the table builder is not changed here. A fix counts the
trials since the last change of the programmed probabilities (or of the label, taken in trial order) and
rebuilds `qvals_table`.
