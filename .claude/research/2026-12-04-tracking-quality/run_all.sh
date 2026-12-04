#!/bin/bash
# Per-epoch pass over the 242 epochs, 8 workers on cores 0-15 (CPU only). Usage: bash run_all.sh
cd "$(dirname "$0")"
export PYTHONPATH=/cumulus/edeno/continuum-swr-replay-tracking-quality/src
export CSR_PROCESSED_DATA_DIR=/cumulus/edeno/continuum-swr-replay/Processed-Data
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/cumulus/edeno/continuum-swr-replay/.venv/bin/python
$PY -c "from common import cohort; print('\n'.join(cohort().epoch_id))" > per_epoch/_ids.txt
split -n r/8 per_epoch/_ids.txt per_epoch/_chunk_
for c in per_epoch/_chunk_*; do
  taskset -c 0-15 $PY per_epoch.py $(cat $c) > $c.log 2>&1 &
done
wait
grep -h '^{' per_epoch/_chunk_*.log | wc -l
