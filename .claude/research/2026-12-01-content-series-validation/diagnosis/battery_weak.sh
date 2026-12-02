#!/bin/bash
# Fast battery: the clock penalties held weak (no REML search), one change at
# a time, j16, seeds 1-5, C3 and C4 (SIMULATION; cores given as $1).
cd /cumulus/edeno/continuum-swr-replay-content-diag
D=.claude/research/2026-12-01-content-series-validation/diagnosis
py() { taskset -c $1 env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 /cumulus/edeno/continuum-swr-replay/.venv/bin/python $D/isolate.py "${@:2}"; }
C=$1; KIND=$2; ANIMAL=${3:-j16}
for cond in weak_clock weak_clock+no_len weak_clock+no_clock weak_clock+no_len+no_clock weak_clock+no_day weak_clock+one_draw weak_clock+no_visit weak_clock+no_len+no_clock+no_visit+no_day; do
  py $C --animal $ANIMAL --kind "$KIND" --condition $cond --models C3 C4 --seeds 1 2 3 4 5
done
for cond in expected expected_no_len expected_no_clock expected_no_len_no_clock expected_visit expected_marginal; do
  py $C --animal $ANIMAL --kind "$KIND" --condition $cond+weak_clock --models C3 C4 --seeds 1
done
