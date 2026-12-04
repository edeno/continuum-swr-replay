#!/bin/bash
# gap_rule.py --extra=0.5 over the cohort in 8 shards (CPU only, cores 72-87).
cd "$(dirname "$0")"
export CSR_PROCESSED_DATA_DIR=/cumulus/edeno/continuum-swr-replay/Processed-Data
export PYTHONPATH=/cumulus/edeno/continuum-swr-replay-long-visits/src:.
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/cumulus/edeno/continuum-swr-replay/.venv/bin/python
mapfile -t IDS < <($PY -c "from common import cohort; print('\n'.join(cohort().epoch_id))")
for k in 0 1 2 3 4 5 6 7; do
  SHARD=()
  for i in "${!IDS[@]}"; do (( i % 8 == k )) && SHARD+=("${IDS[$i]}"); done
  taskset -c 72-87 $PY gap_rule.py --extra=0.5 "${SHARD[@]}" > gap/log_$k.txt 2>&1 &
done
wait
echo ALLDONE
